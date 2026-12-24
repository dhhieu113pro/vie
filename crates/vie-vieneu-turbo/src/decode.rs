//! Greedy decode loop — §Loop (INVENTORY.md), the `_gen_once` greedy path of
//! `onnx_runtime_lite.py:405-431`: per frame `_acoustic_frame` (`:327-359`)
//! + one decode_step, rep-penalty 1.2 / window 64 (`rep_history.py`), EOS on
//! the stacked-row slot0 text logits, frame cap 300. Sampler: greedy branch
//! only — plain argmax after rep-penalty, NO top-k / top-p / tie-breaks
//! (Task 6 ruling: `:259-260` returns before the sort).

use std::collections::{HashMap, VecDeque};

use ort::value::Tensor;

use crate::backbone::{BackboneSession, LoopState};
use crate::types::Inventory;

/// The frame ceiling: `max_new_frames=300` default (spec §defaults; review
/// item 5 — runaway generation stops here instead of spinning forever).
pub const FRAME_CEILING: u32 = 300;
/// Spec defaults carried verbatim (greedy gate needs only these two).
pub const REP_PENALTY: f32 = 1.2;
pub const REP_WINDOW: usize = 64;

const HD: usize = 768;
const NH_LOC: usize = 8;
const HD_LOC: usize = 96;
const VA: usize = 1024;

/// `RepetitionHistory` + `_ChannelWindow` (`rep_history.py:22-51`): sliding
/// window of the last `window` frames per codebook; codes iteration order is
/// irrelevant (penalties apply per logit index, no accumulation).
pub(crate) struct RepHistory {
    seen: [HashMap<i64, u32>; 16],
    order: [VecDeque<i64>; 16],
    window: usize,
}

impl RepHistory {
    pub(crate) fn new(window: usize) -> Self {
        Self {
            seen: Default::default(),
            order: Default::default(),
            window,
        }
    }

    pub(crate) fn add(&mut self, ch: usize, code: i64) {
        *self.seen[ch].entry(code).or_insert(0) += 1;
        if self.window == 0 {
            return;
        }
        self.order[ch].push_back(code);
        if self.order[ch].len() > self.window {
            let old = self.order[ch].pop_front().unwrap();
            if let Some(n) = self.seen[ch].get_mut(&old) {
                *n -= 1;
                if *n == 0 {
                    self.seen[ch].remove(&old);
                }
            }
        }
    }

    /// Codes currently inside the window, for the penalty pass.
    pub(crate) fn codes(&self, ch: usize) -> impl Iterator<Item = i64> + '_ {
        self.seen[ch].keys().copied()
    }
}

/// Greedy path of `_sample` (`onnx_runtime_lite.py:252-260`): repetition
/// penalty over the channel's sliding window (`sel < 0 ? sel*pen : sel/pen`,
/// `:254-258`), then plain argmax — the first maximal index, like numpy's.
fn sample_greedy(logits: &mut [f32], rep_pen: f32, hist: &RepHistory, ch: usize) -> i64 {
    for idx in hist.codes(ch) {
        let sel = logits[idx as usize];
        logits[idx as usize] = if sel < 0.0 { sel * rep_pen } else { sel / rep_pen };
    }
    let mut best = 0_usize;
    for i in 1..VA {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as i64
}

/// Sixteen separate sums let the compiler use SIMD; one running f32 sum cannot.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut sums = [0.0_f32; 16];
    for (a, b) in a.chunks(16).zip(b.chunks(16)) {
        for ((sum, x), y) in sums.iter_mut().zip(a).zip(b) {
            *sum += x * y;
        }
    }
    sums.iter().sum()
}

/// The acoustic logits head: `vec @ audio_emb[ch].T` (f32 row dots;
/// argmax is ulp-robust, unlike a hash gate).
fn audio_logits(vec: &[f32], audio_emb: &[f32], ch: usize) -> [f32; VA] {
    let ch_base = ch * VA * HD;
    let mut out = [0.0_f32; VA];
    for (a, out) in out.iter_mut().enumerate() {
        let row = &audio_emb[ch_base + a * HD..ch_base + (a + 1) * HD];
        *out = dot(vec, row);
    }
    out
}

/// `_acoustic_frame` (`onnx_runtime_lite.py:327-359`): one L_loc cached pass
/// per codebook channel, codes sampled greedily, EOS from the stacked-row
/// slot0 against the text head. Returns (16 codes, eos).
pub(crate) fn acoustic_frame(
    session: &mut BackboneSession,
    h: &[f32],
    hist: &mut RepHistory,
    rep_pen: f32,
    sgs: i64,
) -> Result<([i64; 16], bool), String> {
    let heads = &session.heads;
    let s = sgs as usize;
    if (s + 1) * HD > heads.text_emb.len() {
        return Err(format!("speech_generation_start id {sgs} out of text_emb range"));
    }

    // 1. stacked row: [h, text_emb[sgs]] → (1,2,768), positions [[0,1]].
    let mut tok = vec![0.0_f32; 2 * HD];
    tok[..HD].copy_from_slice(&h[..HD]);
    tok[HD..].copy_from_slice(&heads.text_emb[s * HD..(s + 1) * HD]);
    let (hidden, mut pk, mut pv, _p) =
        acoustic_run(&mut session.acoustic, tok, 2, vec![0, 1], Vec::new(), Vec::new())?;
    let slot0 = hidden[..HD].to_vec();
    let mut logits = audio_logits(&hidden[HD..2 * HD], &heads.audio_emb, 0);
    let code0 = sample_greedy(&mut logits, rep_pen, hist, 0);
    hist.add(0, code0);
    let mut codes = [0_i64; 16];
    codes[0] = code0;

    // 2. channels 1..15: single-token rows, positions [[ch+1]], past carries.
    for ch in 1..16_usize {
        let off = (ch - 1) * VA * HD + (codes[ch - 1] as usize) * HD;
        let emb = heads.audio_emb[off..off + HD].to_vec();
        let (hidden, npk, npv, _) =
            acoustic_run(&mut session.acoustic, emb, 1, vec![ch as i64 + 1], pk, pv)?;
        pk = npk;
        pv = npv;
        let mut logits = audio_logits(&hidden[..HD], &heads.audio_emb, ch);
        let code = sample_greedy(&mut logits, rep_pen, hist, ch);
        hist.add(ch, code);
        codes[ch] = code;
    }

    // 3. EOS: slot0 @ text_emb.T argmax == speech_generation_end (`:357-358`).
    let eos_id = text_argmax(&heads.text_emb, &slot0);
    let eos = eos_id == session.eos_speech as usize;
    Ok((codes, eos))
}

/// one acoustic cached run (§Graphs): token_emb (1,S,768), position_ids
/// (1,S) int64, past_k_0/past_v_0 (1,8,P,96) → hidden + present (P+S).
fn acoustic_run(
    sess: &mut ort::session::Session,
    tok: Vec<f32>,
    s_rows: usize,
    positions: Vec<i64>,
    pk: Vec<f32>,
    pv: Vec<f32>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, usize), String> {
    let p = pk.len() / (NH_LOC * HD_LOC);
    let t = Tensor::from_array(([1usize, s_rows, HD], tok)).map_err(|e| format!("acoustic tok: {e}"))?;
    let pos = Tensor::from_array(([1usize, s_rows], positions))
        .map_err(|e| format!("acoustic pos: {e}"))?;
    let k = Tensor::from_array(([1usize, NH_LOC, p, HD_LOC], pk))
        .map_err(|e| format!("acoustic past_k: {e}"))?;
    let v = Tensor::from_array(([1usize, NH_LOC, p, HD_LOC], pv))
        .map_err(|e| format!("acoustic past_v: {e}"))?;
    let outs = sess
        .run(ort::inputs![
            "token_emb" => t,
            "position_ids" => pos,
            "past_k_0" => k,
            "past_v_0" => v,
        ])
        .map_err(|e| format!("acoustic run: {e}"))?;
    let want = &[1usize, s_rows, HD][..];
    let hidden = crate::backbone::tensor_f32(&outs["hidden"], "acoustic hidden", want)?;
    let want_kv = &[1usize, NH_LOC, p + s_rows, HD_LOC][..];
    let nk =
        crate::backbone::tensor_f32(&outs["present_k_0"], "acoustic present_k_0", want_kv)?;
    let nv =
        crate::backbone::tensor_f32(&outs["present_v_0"], "acoustic present_v_0", want_kv)?;
    Ok((hidden, nk, nv, p + s_rows))
}

/// argmax over the text head (slot0 @ text_emb.T), first-wins like numpy.
fn text_argmax(text_emb: &[f32], slot0: &[f32]) -> usize {
    let n = text_emb.len() / HD;
    let mut best = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for t in 0..n {
        let row = &text_emb[t * HD..(t + 1) * HD];
        let acc = dot(slot0, row);
        if acc > best_val {
            best_val = acc;
            best = t;
        }
    }
    best
}

/// `decode_greedy` — §Loop `_gen_once` greedy (`:405-431`). `max_frames` is
/// capped at 300; frames are appended BEFORE the EOS break (`:414-418`).
pub fn decode_greedy(
    session: &mut BackboneSession,
    state: LoopState,
    inv: &Inventory,
    max_frames: u32,
) -> Result<Vec<[i64; 16]>, String> {
    let mut frames = Vec::with_capacity(max_frames.min(FRAME_CEILING) as usize);
    visit_greedy_frames(session, state, inv, max_frames, |frame| {
        frames.push(frame);
        Ok(())
    })?;
    Ok(frames)
}

pub(crate) fn visit_greedy_frames(
    session: &mut BackboneSession,
    state: LoopState,
    inv: &Inventory,
    max_frames: u32,
    mut emit: impl FnMut([i64; 16]) -> Result<(), String>,
) -> Result<(), String> {
    let cap = max_frames.min(FRAME_CEILING) as usize;
    let tp = state.tp;
    let mut hist = RepHistory::new(REP_WINDOW);
    // prefill: h = out[0][:, -1] (`:411`).
    if tp == 0 {
        return Err("empty prompt".into());
    }
    let mut h = state.hidden[(tp - 1) * HD..tp * HD].to_vec();
    let mut past_k = state.past_k;
    let mut past_v = state.past_v;
    let mut p = tp;

    for t in 0..cap {
        let (codes, eos) = acoustic_frame(
            session,
            &h,
            &mut hist,
            REP_PENALTY,
            inv.speech_generation_start,
        )?;
        // frames.append BEFORE the EOS break (`:414-418`).
        emit(codes)?;
        if eos {
            break;
        }

        // slot row (1,1,17): ch0 = sgs, ch1..16 = the frame's codes
        // (`:419-423`), embedded with the prompt's anchor.
        let mut row = [inv.audio_pad; 17];
        row[0] = inv.speech_generation_start;
        row[1..17].copy_from_slice(&codes);
        let se = session.embed_rows(&[row], &state.anchor)?;

        let emb = Tensor::from_array(([1usize, 1, HD], se)).map_err(|e| format!("slot tensor: {e}"))?;
        let pos = Tensor::from_array(([1usize, 1], vec![(tp + t) as i64]))
            .map_err(|e| format!("slot pos: {e}"))?;
        let mut feed: Vec<(String, ort::value::DynTensor)> = vec![
            ("inputs_embeds".to_owned(), emb.upcast()),
            ("position_ids".to_owned(), pos.upcast()),
        ];
        for i in 0..12 {
            let k = Tensor::from_array(([1usize, 4, p, 64], std::mem::take(&mut past_k[i])))
                .map_err(|e| format!("past_k_{i}: {e}"))?;
            let v = Tensor::from_array(([1usize, 4, p, 64], std::mem::take(&mut past_v[i])))
                .map_err(|e| format!("past_v_{i}: {e}"))?;
            feed.push((format!("past_k_{i}"), k.upcast()));
            feed.push((format!("past_v_{i}"), v.upcast()));
        }
        let outs = session
            .decode
            .run(feed)
            .map_err(|e| format!("decode run: {e}"))?;
        let (sh, hidden) = outs["hidden"]
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("decode hidden: {e}"))?;
        let got: Vec<usize> = sh.iter().map(|d| *d as usize).collect();
        if got != vec![1, 1, HD] {
            return Err(format!("decode hidden shape {got:?} != [1,1,{HD}]"));
        }
        h = hidden.to_vec();
        for i in 0..12 {
            past_k[i] = tensor_kv(&outs, &format!("present_k_{i}"), &[1, 4, p + 1, 64])?;
            past_v[i] = tensor_kv(&outs, &format!("present_v_{i}"), &[1, 4, p + 1, 64])?;
        }
        p += 1;
    }
    Ok(())
}

fn tensor_kv(outs: &ort::session::SessionOutputs<'_>, name: &str, want: &[usize]) -> Result<Vec<f32>, String> {
    crate::backbone::tensor_f32(&outs[name], name, want)
}

#[cfg(test)]
mod tests {
    #[test]
    fn dot_counts_every_value() {
        let a: Vec<f32> = (1..=19).map(|v| v as f32).collect();
        assert_eq!(super::dot(&a, &a), 2470.0);
    }
}
