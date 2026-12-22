//! Speak Vietnamese text while it is still being generated (VieNeu Turbo).
//! Plays through PulseAudio (on WSL, WSLg) with `pacat` from pulseaudio-utils.
//! Speaks the text arguments, or else each line of stdin. Ctrl-C stops.
//!
//! ```sh
//! cargo run --release -p vie-vieneu-turbo --example live_speak -- models "Xin chào."
//! ```

use std::io::{BufRead, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use vie_vieneu_turbo::engine::Engine;
use vie_vieneu_turbo::OrtEnv;

const RATE: u32 = 48_000;
const VOICE: &str = "ngoc_huyen";
// On an i7-12700H under WSL, 8 or more threads were slower than 4.
const THREADS: usize = 4;
/// Audio held back before speech starts, and again after running dry.
// shortcut: fixed sizes; a machine that stays slower than playback still pauses.
const START_BUFFER: Duration = Duration::from_millis(300);
const REFILL_BUFFER: Duration = Duration::from_secs(2);

fn duration(samples: usize) -> Duration {
    Duration::from_secs_f64(samples as f64 / f64::from(RATE))
}

/// Holds audio back until there is enough to ride out slow generation.
#[derive(Default)]
struct Buffer {
    held: Vec<f32>,
    /// When the audio already released will have finished playing.
    end: Option<Instant>,
    playing: bool,
    pauses: usize,
}

impl Buffer {
    /// Add generated audio and return what should be sent to the player now.
    fn push(&mut self, pcm: &[f32], now: Instant) -> Vec<f32> {
        if self.playing && self.end.is_some_and(|end| now > end) {
            self.playing = false;
            self.pauses += 1;
        }
        self.held.extend_from_slice(pcm);
        let target = if self.end.is_none() {
            START_BUFFER
        } else {
            REFILL_BUFFER
        };
        self.playing |= duration(self.held.len()) >= target;
        if self.playing {
            self.release(now)
        } else {
            Vec::new()
        }
    }

    /// Hand over everything held, ready or not.
    fn release(&mut self, now: Instant) -> Vec<f32> {
        let out = std::mem::take(&mut self.held);
        let from = self.end.map_or(now, |end| end.max(now));
        self.end = Some(from + duration(out.len()));
        out
    }
}

fn speak(engine: &mut Engine, models: &Path, text: &str) -> Result<(), String> {
    let mut player = Command::new("pacat")
        .args([
            "--raw",
            "--format=float32le",
            "--channels=1",
            "--latency-msec=100",
        ])
        .arg(format!("--rate={RATE}"))
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|error| format!("start pacat (install pulseaudio-utils): {error}"))?;
    let mut sink = player.stdin.take().expect("stdin is piped");
    // Write from another thread: a full pipe must not stall generation, which
    // needs to run ahead whenever it can.
    let (audio, queued) = mpsc::channel::<Vec<f32>>();
    let writer = std::thread::spawn(move || {
        for pcm in queued {
            let bytes: Vec<u8> = pcm.iter().flat_map(|sample| sample.to_le_bytes()).collect();
            sink.write_all(&bytes)?;
        }
        // Dropping the pipe lets pacat drain what is queued and exit.
        Ok::<(), std::io::Error>(())
    });
    let start = Instant::now();
    let mut buffer = Buffer::default();
    let mut samples = 0;
    let mut send = |pcm: Vec<f32>| {
        if pcm.is_empty() {
            return Ok(());
        }
        if samples == 0 {
            eprintln!("first audio after {} ms", start.elapsed().as_millis());
        }
        samples += pcm.len();
        audio.send(pcm).map_err(|_| "the player stopped".to_owned())
    };
    let result = engine
        .stream(text, VOICE, models, |pcm| {
            send(buffer.push(pcm, Instant::now()))
        })
        .and_then(|()| send(buffer.release(Instant::now())));
    drop(audio);
    let written = writer.join().map_err(|_| "audio writer panicked")?;
    let status = player.wait().map_err(|error| format!("pacat: {error}"))?;
    result?;
    written.map_err(|error| format!("play audio: {error}"))?;
    if !status.success() {
        return Err(format!("pacat failed: {status}"));
    }
    eprintln!(
        "spoke {:.1} s of audio, {} pause(s)",
        duration(samples).as_secs_f64(),
        buffer.pauses
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let models = args
        .next()
        .ok_or("usage: live_speak MODELS_DIR [TEXT...]")?;
    let models = Path::new(&models);
    let text = args.collect::<Vec<_>>().join(" ");
    let ort = OrtEnv::from_env()?.with_cpu_threads(THREADS);
    let mut engine = Engine::load_with_ort(models, ort)?;
    if !text.is_empty() {
        return speak(&mut engine, models, &text);
    }
    eprintln!("ready: type a line and press Enter");
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|error| format!("read stdin: {error}"))?;
        if !line.trim().is_empty() {
            speak(&mut engine, models, &line)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn holds_audio_until_buffered_and_refills_after_running_dry() {
        let t0 = Instant::now();
        let at = |ms| t0 + Duration::from_millis(ms);
        let part = vec![0.0; RATE as usize / 5]; // 0.2 s
        let mut buffer = Buffer::default();
        assert!(buffer.push(&part, at(0)).is_empty()); // below the start buffer
        assert_eq!(buffer.push(&part, at(100)).len(), 2 * part.len()); // ends at 0.5 s
        assert_eq!(buffer.push(&part, at(200)).len(), part.len()); // ends at 0.7 s
        for late in 0..9 {
            assert!(buffer.push(&part, at(1000 + late)).is_empty()); // ran dry: refill
        }
        assert_eq!(buffer.push(&part, at(1100)).len(), 10 * part.len());
        assert_eq!(buffer.pauses, 1);
        assert!(buffer.release(at(1200)).is_empty());
    }
}
