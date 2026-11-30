//! ONNX backbone: prefill + decode_step sessions, heads npz, row embeddings
//! (INVENTORY.md §Graphs / §Prompt / §Loop; ported from `onnx_runtime_lite.py`).

use ort::session::Session;
use ort::value::Tensor;

use crate::tokenize::Prompt;
use crate::types::Inventory;

/// Where "how much RAM is free" comes from — injectable so tests can force a
/// refusal (plan Task 10: stubbed reader trait over `/proc/meminfo`).
pub trait MemInfo {
    fn mem_available(&self) -> u64;
}

/// Available memory in KiB, using the platform's memory accounting.
/// An unavailable measurement reports 0 and fails the guard.
pub struct ProcMemInfo;
impl MemInfo for ProcMemInfo {
    fn mem_available(&self) -> u64 {
        #[cfg(windows)]
        {
            win_avail_kib()
        }
        #[cfg(all(target_os = "ios", not(target_abi = "sim")))]
        {
            extern "C" {
                fn os_proc_available_memory() -> usize;
            }
            // iOS imposes a per-process memory budget on physical devices.
            unsafe { os_proc_available_memory() as u64 / 1024 }
        }
        #[cfg(any(target_os = "macos", all(target_os = "ios", target_abi = "sim")))]
        {
            apple_avail_kib()
        }
        #[cfg(not(any(windows, target_os = "macos", target_os = "ios")))]
        {
            std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|s| {
                    s.lines()
                        .find(|l| l.starts_with("MemAvailable:"))
                        .and_then(|l| {
                            l.split_whitespace()
                                .nth(1)
                                .and_then(|n| n.parse::<u64>().ok())
                        })
                })
                .unwrap_or(0)
        }
    }
}

#[cfg(any(target_os = "macos", all(target_os = "ios", target_abi = "sim")))]
#[allow(deprecated)]
fn apple_avail_kib() -> u64 {
    extern "C" {
        fn mach_port_deallocate(
            task: libc::mach_port_t,
            port: libc::mach_port_t,
        ) -> libc::kern_return_t;
    }

    let mut stats = std::mem::MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let (status, page_size) = unsafe {
        let host = libc::mach_host_self();
        let status = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            stats.as_mut_ptr().cast(),
            &mut count,
        );
        mach_port_deallocate(libc::mach_task_self(), host);
        (status, libc::sysconf(libc::_SC_PAGESIZE))
    };
    if status != libc::KERN_SUCCESS || page_size <= 0 {
        return 0;
    }
    let stats = unsafe { stats.assume_init() };
    (u64::from(stats.free_count) + u64::from(stats.inactive_count)) * page_size as u64 / 1024
}

/// Windows twin of `/proc/meminfo` `MemAvailable`: GlobalMemoryStatusEx's
/// `ullAvailPhys` (bytes) converted to KiB. Without this the Linux-only reader
/// reports 0 on Windows and every session load fails the 1 GB gate.
#[cfg(windows)]
fn win_avail_kib() -> u64 {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended: 0,
    };
    if unsafe { GlobalMemoryStatusEx(&mut status) } == 0 {
        return 0; // fail closed, same as an unreadable /proc/meminfo
    }
    status.ull_avail_phys / 1024
}

/// Fail-closed floor for every engine load. Cramped-but-swapped phones can
/// lower it via `VIENEU_MIN_AVAIL_KIB` — never disabled: values below the 512
/// MiB clamp still approve loads with half a GB of headroom (Android zram
/// swap covers the rest). Default 1 GiB (plan Review Focus item 6).
pub fn min_avail_kib() -> u64 {
    min_avail_kib_with(|k| std::env::var(k).ok())
}

fn min_avail_kib_with(get: fn(&str) -> Option<String>) -> u64 {
    get("VIENEU_MIN_AVAIL_KIB")
        .and_then(|v| v.trim().parse::<u64>().ok())
        .map_or(1024 * 1024, |v| v.max(512 * 1024))
}

/// `vieneu_v3_heads.npz` arrays, loaded once (§Heads; verified shapes there).
#[derive(Debug)]
pub(crate) struct Heads {
    /// [419,768] — text embedding + text LM head.
    pub(crate) text_emb: Vec<f32>,
    /// [16,1024,768] — per-codebook code embeddings.
    pub(crate) audio_emb: Vec<f32>,
    /// [768,192] row-major — the 192→768 xvec_proj Linear.
    pub(crate) xvec_w: Vec<f32>,
    pub(crate) xvec_b: Vec<f32>,    // [768]
    pub(crate) xvec_ln_w: Vec<f32>, // [768]
    pub(crate) xvec_ln_b: Vec<f32>, // [768]
    pub(crate) xvec_ln_eps: f32,
}

impl Heads {
    fn from_npz(path: &std::path::Path) -> Result<Self, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut z = zip::ZipArchive::new(file).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut member = |name: &str| -> Result<Vec<f32>, String> {
            let mut m = z.by_name(name).map_err(|e| format!("{}:{name}: {e}", path.display()))?;
            let mut bytes = Vec::with_capacity(m.size() as usize);
            std::io::Read::read_to_end(&mut m, &mut bytes)
                .map_err(|e| format!("{}:{name}: {e}", path.display()))?;
            parse_npy_f32(&bytes).map_err(|e| format!("{}:{name}: {e}", path.display()))
        };
        let eps_bytes = member("xvec_ln_eps.npy")?;
        if eps_bytes.len() != 1 {
            return Err(format!("{}:xvec_ln_eps.npy: expected a scalar, got {}", path.display(), eps_bytes.len()));
        }
        Ok(Self {
            text_emb: member("text_emb.npy")?,
            audio_emb: member("audio_emb.npy")?,
            xvec_w: member("xvec_w.npy")?,
            xvec_b: member("xvec_b.npy")?,
            xvec_ln_w: member("xvec_ln_w.npy")?,
            xvec_ln_b: member("xvec_ln_b.npy")?,
            xvec_ln_eps: eps_bytes[0],
        })
    }
}

/// Minimal `.npy` (v1/v2 header) → contiguous C-order f32 data. The heads npz
/// is written by `np.savez` on x86: little-endian `<f4`, C-order. The header
/// length field covers the dict plus its padding; payload starts right after.
/// Public because fixture value files (Task 10 `prefill_hidden.npy`) reuse it.
pub fn parse_npy_f32(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        return Err("not an npy file".into());
    }
    let (ulen, hdr_len) = match bytes[6] {
        1 => (10, u16::from_le_bytes([bytes[8], bytes[9]]) as usize),
        2 => (12, u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize),
        v => return Err(format!("npy header version {v} unsupported")),
    };
    if bytes.len() < ulen + hdr_len {
        return Err("truncated npy header".into());
    }
    let hdr = std::str::from_utf8(&bytes[ulen..ulen + hdr_len])
        .map_err(|e| format!("npy header not UTF-8: {e}"))?;
    let descr = hdr
        .split("'descr': '")
        .nth(1)
        .ok_or("npy header missing 'descr'")?
        .split('\'')
        .next()
        .ok_or("npy 'descr' unterminated")?;
    if descr != "<f4" {
        return Err(format!("dtype {descr} unsupported (need <f4)"));
    }
    if hdr.contains("'fortran_order': True") {
        return Err("fortran_order npy unsupported".into());
    }
    let data = &bytes[ulen + hdr_len..];
    if data.len() % 4 != 0 {
        return Err("f32 payload is not a whole number of values".into());
    }
    Ok(data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f32).collect())
}

/// §Loop state carried from prefill into each decode frame.
#[derive(Debug, Clone)]
pub struct LoopState {
    /// Prompt rows T — the present tensors' `P` (§Graphs).
    pub tp: usize,
    /// Prefill `hidden` output, [1,T,768] flattened.
    pub hidden: Vec<f32>,
    /// `present_k_0..11`, [1,4,T,64] flattened, in output order.
    pub past_k: [Vec<f32>; 12],
    /// `present_v_0..11`, [1,4,T,64] flattened, in output order.
    pub past_v: [Vec<f32>; 12],
    /// Speaker anchor (768) — already added to the prompt rows; slot rows in
    /// the decode loop reuse it (§Prompt 6).
    pub anchor: Vec<f32>,
}

#[derive(Debug)]
pub struct BackboneSession {
    pub(crate) prefill: Session,
    /// Decode-step session — Task 11 (greedy loop) runs it per frame.
    pub(crate) decode: Session,
    /// Per-frame local decoder (§Graphs `_acoustic_frame`'s `sess_ac`).
    pub(crate) acoustic: Session,
    pub(crate) heads: Heads,
    pub(crate) audio_pad: i64,
    /// `speech_generation_end` (=6): the loop's EOS.
    pub(crate) eos_speech: i64,
}

impl BackboneSession {
    /// Loads `vieneu_v3_heads.npz` + the prefill/decode_step graphs, applying
    /// the low-RAM guard (plan Task 10).
    pub fn from_env(inv: &Inventory, ort: &crate::OrtEnv) -> Result<Self, String> {
        Self::from_env_with_mem(inv, ort, &ProcMemInfo)
    }

    /// `from_env` with an injectable `MemInfo` — the test hook for the refusal path.
    pub fn from_env_with_mem(inv: &Inventory, ort: &crate::OrtEnv, mem: &dyn MemInfo) -> Result<Self, String> {
        let avail = mem.mem_available();
        let floor = min_avail_kib();
        if avail < floor {
            return Err(format!(
                "not enough RAM to load the backbone sessions: MemAvailable {avail} KiB < {floor} KiB required"
            ));
        }
        let heads = Heads::from_npz(&inv.models_dir.join("vieneu_v3_heads.npz"))?;
        let load = |f: &str| -> Result<Session, String> {
            let path = inv.models_dir.join(f);
            ort.session_builder()
                .and_then(|mut b| b.commit_from_file(&path))
                .map_err(|e| format!("load {}: {e}", path.display()))
        };
        Ok(Self {
            prefill: load("vieneu_prefill.onnx")?,
            decode: load("vieneu_decode_step.onnx")?,
            acoustic: load("vieneu_acoustic_cached.onnx")?,
            heads,
            audio_pad: inv.audio_pad,
            eos_speech: inv.speech_generation_end,
        })
    }

    /// §Loop prefill: embed the prompt rows (§Prompt 5-6) and run
    /// `vieneu_prefill.onnx`, keeping `hidden` and the 12+12 present tensors.
    pub fn prefill(&mut self, prompt: &Prompt) -> Result<LoopState, String> {
        let anchor = self.speaker_anchor(&prompt.spk_emb)?;
        let t = prompt.rows.len();
        let tensor = Tensor::from_array(([1usize, t, 768], self.embed_rows(&prompt.rows, &anchor)?))
            .map_err(|e| format!("embeds tensor: {e}"))?;
        let outs = self
            .prefill
            .run(ort::inputs!["inputs_embeds" => tensor])
            .map_err(|e| format!("prefill run: {e}"))?;

        let hidden = tensor_f32(&outs["hidden"], "hidden", &[1, t, 768])?;
        let mut past_k: [Vec<f32>; 12] = Default::default();
        let mut past_v: [Vec<f32>; 12] = Default::default();
        for i in 0..12 {
            past_k[i] = tensor_f32(&outs[format!("present_k_{i}")], &format!("present_k_{i}"), &[1, 4, t, 64])?;
            past_v[i] = tensor_f32(&outs[format!("present_v_{i}")], &format!("present_v_{i}"), &[1, 4, t, 64])?;
        }
        Ok(LoopState { tp: t, hidden, past_k, past_v, anchor })
    }

    /// `_speaker_anchor` (`onnx_runtime_lite.py:225-238`): Linear + LayerNorm,
    /// f32 end to end. All-zero embeddings are rejected like the source does.
    fn speaker_anchor(&self, spk_emb: &[f32; 192]) -> Result<Vec<f32>, String> {
        if !spk_emb.iter().any(|&v| v != 0.0) {
            return Err("speaker_emb is all-zero — not a valid speaker anchor.".into());
        }
        let h = &self.heads;
        // v = speaker_emb @ xvec_w.T + xvec_b — xvec_w is [768,192] row-major,
        // so column `k` of the transpose is a contiguous row of xvec_w.
        let mut v = h.xvec_b.clone();
        for (r, out) in v.iter_mut().enumerate() {
            let w = &h.xvec_w[r * 192..(r + 1) * 192];
            let mut acc = 0.0_f32;
            for (x, wv) in spk_emb.iter().zip(w) {
                acc += x * wv;
            }
            *out += acc;
        }
        let mean = v.iter().sum::<f32>() / v.len() as f32;
        let var = v.iter().map(|x| { let d = x - mean; d * d }).sum::<f32>() / v.len() as f32;
        let std = (var + h.xvec_ln_eps).sqrt();
        for k in 0..768 {
            let norm = (v[k] - mean) / std;
            v[k] = norm * h.xvec_ln_w[k] + h.xvec_ln_b[k];
        }
        Ok(v)
    }

    /// `_embed_rows` (`onnx_runtime_lite.py:240-250`): (T,17) int rows →
    /// (T,768) f32. Gather ch0, add every valid audio-channel embedding, then
    /// the speaker anchor — elementwise in the source's order for f32 parity.
    /// `pub(crate)`: the decode loop embeds its slot rows with it too.
    pub(crate) fn embed_rows(&self, rows: &[[i64; 17]], anchor: &[f32]) -> Result<Vec<f32>, String> {
        let h = &self.heads;
        let hid = 768_usize;
        let mut emb = Vec::with_capacity(rows.len() * hid);
        for row in rows {
            let t0 = row[0] as usize;
            if t0 >= h.text_emb.len() / hid {
                return Err(format!("text id {t0} out of range 0..{}", h.text_emb.len() / hid));
            }
            let base = emb.len();
            emb.extend_from_slice(&h.text_emb[t0 * hid..(t0 + 1) * hid]);
            for ch in 0..16_usize {
                let id = row[ch + 1];
                if id == self.audio_pad {
                    continue; // masked by `valid` in the source
                }
                if !(0..1024).contains(&id) {
                    return Err(format!("audio code {id} out of range 0..1024"));
                }
                let off = ch * 1024 * hid + (id as usize) * hid;
                let src = &h.audio_emb[off..off + hid];
                for k in 0..hid {
                    emb[base + k] += src[k];
                }
            }
            for k in 0..hid {
                emb[base + k] += anchor[k];
            }
        }
        Ok(emb)
    }
}

pub fn tensor_f32(out: &ort::value::DynValue, name: &str, want: &[usize]) -> Result<Vec<f32>, String> {
    let (shape, data) = out
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("{name} extract: {e}"))?;
    let got: Vec<usize> = shape.iter().map(|d| *d as usize).collect();
    if got != want {
        return Err(format!("{name} shape {got:?} != {want:?}"));
    }
    Ok(data.to_vec())
}

#[cfg(test)]
mod tests {
    use super::min_avail_kib_with;

    #[test]
    fn min_floor_is_tunable_but_never_off() {
        assert_eq!(min_avail_kib_with(|_| None), 1024 * 1024);
        assert_eq!(min_avail_kib_with(|_| Some("600000".into())), 600000);
        // junk env → default; below-clamp values still approve with 512 MiB
        assert_eq!(min_avail_kib_with(|_| Some("junk".into())), 1024 * 1024);
        assert_eq!(min_avail_kib_with(|_| Some("1000".into())), 512 * 1024);
        assert_eq!(min_avail_kib_with(|_| Some("0".into())), 512 * 1024);
    }
}
