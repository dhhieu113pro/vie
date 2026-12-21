mod support;

use serde_json::{json, Value};
use std::{
    cell::RefCell,
    env,
    ffi::{c_int, CString},
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process, slice, thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};
use support::{inspect_wav, Reader};

const RATE: u32 = 48_000;
const THRESHOLD: f32 = 0.005_623_413; // -45 dBFS; a non-silence proxy, not speech detection.
const EOF_MS: u64 = 2800;
const TRACE: &[(u64, &str, bool)] = &[
    (0, "Hôm nay,", false),
    (120, " mình thử tính năng đọc tiếng Việt", false),
    (280, " ngay khi câu trả lời đang xuất hiện.", true),
    (540, "Sau đó, Vie sẽ đọc tiếp nội dung mới", false),
    (780, " mà không cần đợi hết cả đoạn văn.", true),
    (1100, "Bạn vẫn có thể bấm dừng", false),
    (1420, " bất cứ lúc nào đang nghe.", true),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    FullWav,
    FullPcm,
    SentencePcm,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::FullWav => "full-wav",
            Self::FullPcm => "full-pcm",
            Self::SentencePcm => "sentence-pcm",
        }
    }
    fn parse(s: &str) -> Result<Self, String> {
        [Self::FullWav, Self::FullPcm, Self::SentencePcm]
            .into_iter()
            .find(|m| m.name() == s)
            .ok_or_else(|| format!("unknown mode: {s}"))
    }
}

fn jobs(mode: Mode) -> Vec<(u64, String)> {
    if mode != Mode::SentencePcm {
        return vec![(EOF_MS, TRACE.iter().map(|(_, text, _)| *text).collect())];
    }
    let mut result = Vec::new();
    let mut text = String::new();
    for &(at, fragment, end) in TRACE {
        text.push_str(fragment);
        if end {
            result.push((at, std::mem::take(&mut text)));
        }
    }
    assert!(text.is_empty(), "fixture has an uncommitted tail");
    result
}

#[derive(Default)]
struct PcmStats {
    samples: u64,
    first_pcm: Option<Duration>,
    first_non_silent: Option<Duration>,
}
impl PcmStats {
    fn add(&mut self, samples: &[f32], at: Duration) {
        if samples.is_empty() {
            return;
        }
        self.samples += samples.len() as u64;
        self.first_pcm.get_or_insert(at);
        if self.first_non_silent.is_none() && samples.iter().any(|x| x.abs() > THRESHOLD) {
            self.first_non_silent = Some(at);
        }
    }
}

thread_local! {
    static CALLBACK: RefCell<Option<(Instant, PcmStats)>> = const { RefCell::new(None) };
}
extern "C" fn emit_pcm(buffer: *const f32, len: usize) -> c_int {
    if len == 0 {
        return 0;
    }
    if buffer.is_null() || len > isize::MAX as usize / std::mem::size_of::<f32>() {
        return 1;
    }
    let at = Instant::now();
    // The reader invokes this synchronously on the caller's thread and lends
    // this aligned sample slice only until the callback returns.
    let pcm = unsafe { slice::from_raw_parts(buffer, len) };
    CALLBACK.with(|slot| match slot.try_borrow_mut() {
        Ok(mut state) => match state.as_mut() {
            Some((start, stats)) => {
                stats.add(pcm, at.saturating_duration_since(*start));
                0
            }
            None => 1,
        },
        Err(_) => 1,
    })
}

fn ms(value: Duration) -> f64 {
    value.as_secs_f64() * 1000.0
}
fn wait_until(start: Instant, ms: u64) {
    let delay = Duration::from_millis(ms).saturating_sub(start.elapsed());
    if !delay.is_zero() {
        thread::sleep(delay);
    }
}

struct Trial {
    mode: Mode,
    first_release: u64,
    first_call: Duration,
    stats: PcmStats,
    non_silent: Duration,
    first_job_complete: Duration,
    last_job_complete: Duration,
    active: Duration,
    calls: usize,
}
impl Trial {
    fn early(&self) -> bool {
        self.non_silent < Duration::from_millis(EOF_MS)
    }
    fn audio_seconds(&self) -> f64 {
        self.stats.samples as f64 / f64::from(RATE)
    }
    fn rtf(&self) -> f64 {
        self.active.as_secs_f64() / self.audio_seconds()
    }
    fn record(&self, phase: &str) -> Value {
        json!({
            "event": "trial", "phase": phase, "mode": self.mode.name(),
            "first_commit_available_ms": self.first_release, "first_call_ms": ms(self.first_call),
            "first_pcm_available_ms": self.stats.first_pcm.map(ms),
            "first_non_silent_available_ms": ms(self.non_silent),
            "first_job_complete_ms": ms(self.first_job_complete),
            "call_to_non_silent_ms": ms(self.non_silent.saturating_sub(self.first_call)),
            "input_eof_ms": EOF_MS, "pcm_before_input_eof": self.early(),
            "final_pcm_or_wav_available_ms": ms(self.last_job_complete),
            "audio_seconds": self.audio_seconds(), "active_rtf": self.rtf(), "calls": self.calls,
        })
    }
}

fn run(
    reader: &Reader,
    mode: Mode,
    voice: &CString,
    output: &Path,
    next_id: &mut u64,
) -> Result<Trial, String> {
    let start = Instant::now();
    let jobs = jobs(mode);
    let mut stats = PcmStats::default();
    let mut active = Duration::ZERO;
    let mut first_call = Duration::ZERO;
    let mut first_job_complete = Duration::ZERO;
    let mut last_job_complete = Duration::ZERO;
    for (index, (at, text)) in jobs.iter().enumerate() {
        let text = CString::new(text.as_str()).map_err(|e| e.to_string())?;
        wait_until(start, *at);
        let call = start.elapsed();
        if index == 0 {
            first_call = call;
        }
        let complete;
        if mode == Mode::FullWav {
            reader.synthesize(c"vieneu-turbo", &text, Some(voice), output)?;
            complete = start.elapsed();
            let (samples, voiced) = inspect_wav(output, RATE, THRESHOLD)?;
            stats.samples = samples;
            stats.first_pcm = (samples > 0).then_some(complete);
            stats.first_non_silent = voiced.then_some(complete);
        } else {
            *next_id = next_id.checked_add(1).ok_or("stream ID exhausted")?;
            CALLBACK.with(|slot| *slot.borrow_mut() = Some((start, std::mem::take(&mut stats))));
            let result = reader.stream(&text, Some(voice), *next_id, emit_pcm);
            complete = start.elapsed();
            stats = CALLBACK
                .with(|slot| slot.borrow_mut().take())
                .ok_or("missing callback state")?
                .1;
            result?;
        }
        if index == 0 {
            first_job_complete = complete;
        }
        active += complete.saturating_sub(call);
        last_job_complete = complete;
    }
    let non_silent = stats
        .first_non_silent
        .ok_or("no PCM above the non-silence threshold")?;
    wait_until(start, EOF_MS);
    Ok(Trial {
        mode,
        first_release: jobs[0].0,
        first_call,
        stats,
        non_silent,
        first_job_complete,
        last_job_complete,
        active,
        calls: jobs.len(),
    })
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    let middle = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    }
}

struct Temp(PathBuf);
impl Temp {
    fn create() -> Result<Self, String> {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(|e| e.to_string())?
            .as_nanos();
        let output = env::temp_dir().join(format!("vie-live-bench-{}-{now}", process::id()));
        fs::create_dir(&output).map_err(|e| e.to_string())?;
        Ok(Self(output))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn emit(line: Value) -> Result<(), String> {
    let mut out = io::stdout().lock();
    writeln!(out, "{line}")
        .and_then(|_| out.flush())
        .map_err(|e| e.to_string())
}

fn execute() -> Result<(), String> {
    let mut args = env::args().skip(1);
    let usage = "usage: live_reader_bench LIBVIEFFI MODELS --core-revision REV --model-revision REV [--voice ID] [--app-revision REV] [--ort-version VER] [--repeat N] [--mode full-wav|full-pcm|sentence-pcm]...";
    let library = args.next().ok_or(usage)?;
    if matches!(library.as_str(), "--help" | "-h") {
        println!("{usage}");
        return Ok(());
    }
    let models = args.next().ok_or(usage)?;
    let mut voice = "minh_quan_pro".to_owned();
    let mut modes = Vec::new();
    let mut repeat: usize = 5;
    let (mut core, mut model, mut app, mut ort) = (None, None, None, None);
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag.as_str() {
            "--voice" => voice = value,
            "--core-revision" => core = Some(value),
            "--model-revision" => model = Some(value),
            "--app-revision" => app = Some(value),
            "--ort-version" => ort = Some(value),
            "--repeat" => repeat = value.parse().map_err(|_| "invalid repeat count")?,
            "--mode" => modes.push(Mode::parse(&value)?),
            _ => return Err(format!("unknown argument {flag}\n{usage}")),
        }
    }
    if repeat == 0 {
        return Err("repeat must be positive".into());
    }
    if modes.is_empty() {
        modes.extend([Mode::FullWav, Mode::FullPcm, Mode::SentencePcm]);
    }
    let (core, model) = (core.ok_or(usage)?, model.ok_or(usage)?);
    let voice_c = CString::new(voice.as_str()).map_err(|e| e.to_string())?;
    let scratch = Temp::create()?;
    let output = scratch.0.join("baseline.wav");
    emit(
        json!({"event":"environment","system":format!("{}-{}",env::consts::OS,env::consts::ARCH),"core":core,"model":model,
        "app":app,"ort":ort,"voice":voice,"provider":"library default","sample_rate":RATE,"threshold_dbfs":-45,"playback_measured":false}),
    )?;
    for mode in modes {
        let reader = Reader::open(Path::new(&library), Path::new(&models))?;
        let mut id = 0;
        emit(run(&reader, mode, &voice_c, &output, &mut id)?.record("first_on_handle"))?;
        let mut durations = Vec::new();
        let mut rtfs = Vec::new();
        let mut early = 0;
        for _ in 0..repeat {
            let trial = run(&reader, mode, &voice_c, &output, &mut id)?;
            durations.push(ms(trial.non_silent));
            rtfs.push(trial.rtf());
            early += usize::from(trial.early());
            emit(trial.record("warm"))?;
        }
        let p50 = median(&mut durations);
        let p95 = (repeat >= 20).then(|| durations[(repeat as f64 * 0.95).ceil() as usize - 1]);
        emit(
            json!({"event":"summary","mode":mode.name(),"warm_trials":repeat,"non_silent_p50_ms":p50,
            "non_silent_p95_ms":p95,"early_pcm_count":early,"median_active_rtf":median(&mut rtfs)}),
        )?;
    }
    Ok(())
}

fn main() {
    if let Err(error) = execute() {
        eprintln!("{error}");
        process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn modes_use_identical_text_and_sentence_release_precedes_eof() {
        let sentence = jobs(Mode::SentencePcm);
        let full = jobs(Mode::FullPcm);
        assert_eq!(full, jobs(Mode::FullWav));
        assert_eq!(
            full[0].1,
            sentence
                .iter()
                .map(|(_, text)| text.as_str())
                .collect::<String>()
        );
        assert!(sentence.iter().all(|&(at, _)| at < EOF_MS));
    }
    #[test]
    fn a_pcm_packet_can_precede_non_silent_audio() {
        let mut stats = PcmStats::default();
        stats.add(&[0.0, 0.001], Duration::from_millis(100));
        stats.add(&[0.01], Duration::from_millis(200));
        assert_eq!(stats.samples, 3);
        assert_eq!(stats.first_pcm, Some(Duration::from_millis(100)));
        assert_eq!(stats.first_non_silent, Some(Duration::from_millis(200)));
    }
    #[test]
    fn median_handles_even_sample_counts() {
        assert_eq!(median(&mut [30.0, 10.0, 20.0, 0.0]), 15.0);
    }
}
