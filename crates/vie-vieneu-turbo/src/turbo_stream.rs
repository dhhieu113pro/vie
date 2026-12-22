use ort::{
    session::Session,
    value::{DynValue, Tensor},
};

use crate::{
    backbone::{self, MemInfo},
    codec::mono_samples,
    decode::visit_greedy_frames,
    synthesize::{edge_silence, gap_silence_seconds},
    tokenize::{build_prompt, phonemize_with_emotions},
    BackboneSession, Inventory, Opts, OrtEnv, VoicePack,
};

const SAMPLE_RATE: u32 = 48_000;
const SAMPLES_PER_FRAME: usize = 3840;
/// Codec frames (80 ms each) per emitted block. Small blocks let a player start
/// early without running dry while the next one is generated.
const BATCH_FRAMES: usize = 4;

/// A reusable VieNeu Turbo model and streaming codec.
pub struct TurboStreamSession {
    backbone: BackboneSession,
    codec: TurboStreamCodec,
    inventory: Inventory,
    opts: Opts,
}

impl TurboStreamSession {
    /// Load this session ahead of the first read to avoid model load latency.
    pub fn load(inventory: Inventory, opts: Opts, ort: &OrtEnv) -> Result<Self, String> {
        if opts.max_frames == 0 {
            return Err("streaming requires a positive frame limit".into());
        }
        let codec = TurboStreamCodec::load(&opts.codec_dir, ort)?;
        let backbone = BackboneSession::from_env(&inventory, ort)?;
        Ok(Self {
            backbone,
            codec,
            inventory,
            opts,
        })
    }

    /// Emit 48 kHz mono f32 PCM as it becomes available. Returning an error
    /// from the sink stops synthesis. Samples delivered before an error are
    /// already part of the stream.
    pub fn synthesize(
        &mut self,
        text: &str,
        voice: &VoicePack,
        emit: impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        self.codec.synthesize(
            &mut self.backbone,
            &self.inventory,
            &self.opts,
            text,
            voice,
            emit,
        )
    }
}

/// The incremental MOSS decoder for callers with an existing Turbo backbone.
pub struct TurboStreamCodec(Session);

impl TurboStreamCodec {
    pub fn load(dir: &std::path::Path, ort: &OrtEnv) -> Result<Self, String> {
        let available = backbone::ProcMemInfo.mem_available();
        let floor = backbone::min_avail_kib();
        if available < floor {
            return Err(format!(
                "not enough RAM to load the streaming codec: MemAvailable {available} KiB < {floor} KiB required"
            ));
        }

        let path = dir.join("moss_audio_tokenizer_decode_step.onnx");
        let codec = ort
            .session_builder()
            .and_then(|mut builder| builder.commit_from_file(&path))
            .map_err(|err| format!("load {}: {err}", path.display()))?;
        Ok(Self(codec))
    }

    /// Emit 48 kHz mono f32 PCM with an already loaded synthesis backbone.
    pub fn synthesize(
        &mut self,
        backbone: &mut BackboneSession,
        inventory: &Inventory,
        opts: &Opts,
        text: &str,
        voice: &VoicePack,
        mut emit: impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        if opts.max_frames == 0 {
            return Err("streaming requires a positive frame limit".into());
        }
        if text.trim().is_empty() {
            return Err("empty text".into());
        }
        let phonemes = phonemize_with_emotions(text, &opts.dict_path)?;
        let (chunks, gaps) = crate::chunk_phonemes_with_gaps(&phonemes);
        if chunks.is_empty() {
            return Err("empty text".into());
        }

        let mut tail = 0;
        for (index, chunk) in chunks.iter().enumerate() {
            let prompt = build_prompt(chunk, voice, inventory)?;
            let state = backbone.prefill(&prompt)?;

            let pause = if index == 0 {
                0
            } else {
                (gap_silence_seconds(gaps[index - 1]) * f64::from(SAMPLE_RATE)) as usize
            };
            let mut boundary = ChunkBoundary::new(pause.saturating_sub(tail));
            let mut codec_state = CodecState::new()?;
            let mut frames = Vec::with_capacity(BATCH_FRAMES);
            let codec = &mut self.0;
            visit_greedy_frames(backbone, state, inventory, opts.max_frames, |frame| {
                frames.push(frame);
                if frames.len() == BATCH_FRAMES {
                    let partial = codec_state.decode(codec, &frames)?;
                    boundary.push(&partial, &mut emit)?;
                    frames.clear();
                }
                Ok(())
            })?;
            if !frames.is_empty() {
                let partial = codec_state.decode(codec, &frames)?;
                boundary.push(&partial, &mut emit)?;
            }
            boundary.flush(&mut emit)?;
            tail = boundary.tail;
        }
        Ok(())
    }
}

/// PCM batches are multiples of the 10 ms window used by edge_silence.
struct ChunkBoundary {
    pause: usize,
    leading: Vec<f32>,
    tail: usize,
}

impl ChunkBoundary {
    fn new(pause: usize) -> Self {
        Self {
            pause,
            leading: Vec::new(),
            tail: 0,
        }
    }

    fn push(
        &mut self,
        pcm: &[f32],
        emit: &mut impl FnMut(&[f32]) -> Result<(), String>,
    ) -> Result<(), String> {
        let (lead, tail) = edge_silence(pcm, SAMPLE_RATE);
        let silent = lead == pcm.len();
        self.tail = if silent { self.tail + lead } else { tail };

        if self.pause > 0 {
            self.leading.extend_from_slice(pcm);
            self.pause = self.pause.saturating_sub(lead);
            if !silent || self.pause == 0 {
                self.flush(emit)?;
            }
        } else {
            emit(pcm)?;
        }
        Ok(())
    }

    fn flush(&mut self, emit: &mut impl FnMut(&[f32]) -> Result<(), String>) -> Result<(), String> {
        if !self.leading.is_empty() {
            if self.pause > 0 {
                emit(&vec![0.0; self.pause])?;
            }
            emit(&self.leading)?;
            self.leading.clear();
            self.pause = 0;
        }
        Ok(())
    }
}

struct CodecState {
    names: Vec<(String, String)>,
    values: Vec<DynValue>,
}

impl CodecState {
    fn new() -> Result<Self, String> {
        let mut state = Self {
            names: Vec::new(),
            values: Vec::new(),
        };
        for i in 0..4 {
            state.add("transformer_offset", i, tensor([1], vec![0_i32])?);
        }
        // Pinned OpenMOSS Nano ONNX streaming_decode metadata, batch size one.
        let contexts = [
            500, 500, 500, 500, 800, 800, 1200, 1200, 1600, 1600, 1600, 1600,
        ];
        for (i, context) in contexts.into_iter().enumerate() {
            state.add("attn_offset", i, tensor([1], vec![0_i32])?);
            let cache_shape = [1, 4, context, 64];
            let cache_size = 4 * context * 64;
            state.add(
                "attn_cached_keys",
                i,
                tensor(cache_shape, vec![0.0_f32; cache_size])?,
            );
            state.add(
                "attn_cached_values",
                i,
                tensor(cache_shape, vec![0.0_f32; cache_size])?,
            );
            state.add(
                "attn_cached_positions",
                i,
                tensor([1, context], vec![-1_i32; context])?,
            );
        }
        Ok(state)
    }

    fn add(&mut self, name: &str, index: usize, value: DynValue) {
        self.names
            .push((format!("{name}_{index}"), format!("{name}_out_{index}")));
        self.values.push(value);
    }

    fn decode(&mut self, session: &mut Session, frames: &[[i64; 16]]) -> Result<Vec<f32>, String> {
        let count = frames.len();
        let flat: Vec<i32> = frames.iter().flatten().map(|&code| code as i32).collect();
        let mut inputs = vec![
            ("audio_codes".to_owned(), tensor([1, count, 16], flat)?),
            (
                "audio_code_lengths".to_owned(),
                tensor([1], vec![count as i32])?,
            ),
        ];
        inputs.extend(
            self.names
                .iter()
                .map(|(input, _)| input.clone())
                .zip(self.values.drain(..)),
        );

        let mut outputs = session
            .run(inputs)
            .map_err(|err| format!("streaming codec run: {err}"))?;
        let pcm = mono_samples(&outputs)?;
        if pcm.len() != count * SAMPLES_PER_FRAME {
            return Err(format!(
                "unexpected streaming PCM length for {count} codec frames: {}",
                pcm.len()
            ));
        }
        for (_, output) in &self.names {
            self.values.push(
                outputs
                    .remove(output)
                    .ok_or_else(|| format!("missing streaming codec state output {output}"))?,
            );
        }
        Ok(pcm)
    }
}

fn tensor<
    T: ort::value::PrimitiveTensorElementType + Copy + std::fmt::Debug + 'static,
    const N: usize,
>(
    shape: [usize; N],
    values: Vec<T>,
) -> Result<DynValue, String> {
    Tensor::from_array((shape, values))
        .map(|value| value.into_dyn())
        .map_err(|err| format!("streaming codec tensor: {err}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_boundary_matches_offline_padding() {
        let speech = vec![0.5; SAMPLES_PER_FRAME];
        let silence = vec![0.0; SAMPLES_PER_FRAME];
        let pause = |seconds| (seconds * f64::from(SAMPLE_RATE)) as usize;
        for next in [
            vec![speech.clone()],
            vec![silence.clone(), speech.clone(), silence.clone()],
            vec![silence.clone(), silence.clone(), speech.clone()],
            vec![silence.clone()],
        ] {
            let parts = [vec![speech.clone(), silence.clone()], next];
            let chunks: Vec<Vec<f32>> = parts.iter().map(|parts| parts.concat()).collect();
            let expected = crate::join_chunks_with_pauses(&chunks, &[0.3], SAMPLE_RATE);
            let mut actual = Vec::new();
            let mut emit = |pcm: &[f32]| {
                actual.extend_from_slice(pcm);
                Ok(())
            };
            let mut first = ChunkBoundary::new(0);
            for part in &parts[0] {
                first.push(part, &mut emit).unwrap();
            }
            let mut next = ChunkBoundary::new(pause(0.3_f64) - first.tail);
            for part in &parts[1] {
                next.push(part, &mut emit).unwrap();
            }
            next.flush(&mut emit).unwrap();
            assert_eq!(actual, expected);
        }
    }
}
