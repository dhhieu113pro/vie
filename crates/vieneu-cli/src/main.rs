//! `vieneu` CLI (plan Task 13). Greedy-only parity-path composition;
//! args per the brief. `--models` = the repo models ROOT (contains
//! `vieneu_turbo/`, `moss_onnx/`, `voices/`); the g2p dict comes from
//! `SEA_G2P_BIN` or the repo's default third_party path.

use std::path::PathBuf;
use std::process::exit;
use std::time::Instant;

fn main() {
    exit(run());
}

fn run() -> i32 {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let r = if argv.first().map(|s| s.as_str()) == Some("enroll") {
        enroll_run(&argv[1..])
    } else {
        cli(&argv)
    };
    match r {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("vieneu: {e}");
            1
        }
    }
}

fn enroll_run(argv: &[String]) -> Result<(), String> {
    let mut ref_audio = None;
    let mut name: Option<String> = None;
    let mut models = None;
    let mut no_denoise = false;
    let mut force = false;
    let mut i = 0;
    while i < argv.len() {
        let f = argv[i].as_str();
        let mut step = 2;
        let val = |k: usize| -> Result<String, String> {
            argv.get(k)
                .map(|s| s.to_owned())
                .ok_or_else(|| format!("{f} needs a value"))
        };
        match f {
            "--ref-audio" => ref_audio = Some(val(i + 1)?),
            "--name" => name = Some(val(i + 1)?),
            "--models" => models = Some(PathBuf::from(val(i + 1)?)),
            "--no-denoise" => {
                step = 1;
                no_denoise = true;
            }
            "--force" => {
                step = 1;
                force = true;
            }
            _ => return Err(format!("enroll: unknown flag {f}; usage:\n  vieneu enroll --ref-audio <wav> [--name <slug>] --models <models-root> [--no-denoise] [--force]\n  (name defaults to the filename stem)")),
        }
        i += step;
    }
    let ref_audio = ref_audio
        .map(PathBuf::from)
        .ok_or_else(|| "enroll: --ref-audio <wav> is required".to_owned())?;
    let models = models
        .ok_or_else(|| "enroll: --models <models-root> is required".to_owned())?;

    // name rules straight from user_voices.py:131-134; default = filename stem.
    let name = match name {
        Some(n) => n.trim().to_owned(),
        None => ref_audio
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .trim()
            .to_owned(),
    };
    if name.is_empty() {
        return Err("voice name is empty — pass --name".into());
    }
    if name.chars().count() > 40 {
        return Err("voice name: max 40 chars".into());
    }
    if name.contains('—') {
        return Err("voice name must not contain the em dash (—)".into());
    }

    // pack collision BEFORE any model/audio read (Review Focus 4): an
    // existing non-empty dir is never overwritten without --force.
    let pack_dir = models.join("voices").join(&name);
    let has_files = std::fs::read_dir(&pack_dir)
        .map(|d| d.flatten().count() > 0)
        .unwrap_or(false);
    if has_files && !force {
        return Err(format!(
            "voice pack dir `{}` already has content; pass --force to overwrite it",
            pack_dir.display()
        ));
    }

    // WAV format check before any model load (Review Focus 1)
    let (wav, sr) = vie_vieneu_turbo::read_wav_mono(&ref_audio)?;

    let t0 = Instant::now();
    let ort = vie_vieneu_turbo::OrtEnv::from_env()?;
    let inv = vie_vieneu_turbo::Inventory::from_models_dir(&models.join("vieneu_turbo"))?;
    let mut assets = vie_vieneu_turbo::enroll::load_assets(&inv, &ort)?;
    let mut pack = vie_vieneu_turbo::enroll::enroll_clip(&inv, &mut assets, &wav, sr, !no_denoise)?;
    vie_vieneu_turbo::save_voice_pack(&pack_dir, &pack)?;
    pack.dir = pack_dir.clone();

    let secs = t0.elapsed().as_secs_f64();
    println!(
        "RESULT pack={} frames={} emb=192 denoise={} secs={secs:.2} hwm_kb={}",
        pack_dir.display(),
        pack.codes.len(),
        !no_denoise,
        hwm_kb(),
    );
    Ok(())
}

fn usage() -> String {
    "--text <s> | --text-file <p>  --voice <dir>  --out <wav>  --models <models-root>\n\
     [--greedy] [--codes-out <f>] [--repetition-penalty <1.2>]\n\
     [--temperature <0.0>] [--top-k <n>] [--top-p <p>] [--seed <n>] — greedy-only in this \
     phase; anything other than the greedy defaults is rejected"
        .to_owned()
}

fn cli(argv: &[String]) -> Result<(), String> {
    let argv: Vec<String> = argv.to_vec();
    let (mut text, mut voice, mut out, mut models) = (None, None, None, None);
    let mut codes_out = None;
    // Sampler args are parsed so the binary exposes them, but the engine is
    // greedy-only (§Loop step 2): only the greedy defaults are accepted.
    let mut saw_sampler = false;
    let mut i = 0;
    while i < argv.len() {
        let f = argv[i].as_str();
        // Steps consumed by THIS flag (--greedy has no value).
        let mut step = 2;
        let val = |k: usize| -> Result<String, String> {
            argv.get(k)
                .map(|s| s.to_owned())
                .ok_or_else(|| format!("{f} needs a value; usage:\n{}", usage()))
        };
        match f {
            "--text" => text = Some(val(i + 1)?),
            "--text-file" => {
                text = Some(std::fs::read_to_string(val(i + 1)?).map_err(|e| format!("{f}: {e}"))?)
            }
            "--voice" => voice = Some(PathBuf::from(val(i + 1)?)),
            "--out" => out = Some(PathBuf::from(val(i + 1)?)),
            "--models" => models = Some(PathBuf::from(val(i + 1)?)),
            "--codes-out" => codes_out = Some(PathBuf::from(val(i + 1)?)),
            "--greedy" => step = 1,
            "--temperature" | "--top-k" | "--top-p" | "--seed" | "--repetition-penalty" => {
                val(i + 1)?;
                saw_sampler = true;
            }
            _ => return Err(format!("unknown flag {f}; usage:\n{}", usage())),
        }
        i += step;
    }
    if saw_sampler {
        return Err(
            "greedy is the only decode path in this phase (temperature=0 argmax; \
             INVENTORY §Loop Ruling) — sampled decoding arrives in Phase 4"
                .into(),
        );
    }
    let (text, voice, out, models) = match (text, voice, out, models) {
        (Some(t), Some(v), Some(o), Some(m)) => (t, v, o, m),
        _ => return Err(format!("missing required args; usage:\n{}", usage())),
    };
    // Validate BEFORE any model load: nonexistent --models must not preempt it.
    if text.trim().is_empty() {
        return Err(format!("empty text (--text/--text-file); out: {}", out.display()));
    }

    let dict = std::env::var_os("SEA_G2P_BIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("third_party/sea-g2p/python/sea_g2p/sea_g2p.bin"));
    let ort = vie_vieneu_turbo::OrtEnv::from_env()?;
    let inv = vie_vieneu_turbo::Inventory::from_models_dir(&models.join("vieneu_turbo"))?;
    let voice_pack = vie_vieneu_turbo::load_voice_pack(&voice)?;
    let opts = vie_vieneu_turbo::Opts {
        dict_path: dict,
        codec_dir: models.join("moss_onnx"),
        max_frames: 300,
    };

    let t0 = Instant::now();
    let codes = vie_vieneu_turbo::synthesize_codes(&text, voice_pack, &opts, &ort, &inv)?;
    let mut acoustic = vie_vieneu_turbo::AcousticSession {};
    let frames = vie_vieneu_turbo::render(&codes, &mut acoustic)?;
    let mut codec = vie_vieneu_turbo::CodecSession::from_env(&opts.codec_dir, &ort)?;
    let samples = vie_vieneu_turbo::codec_decode(&frames, &mut codec)?;
    vie_vieneu_turbo::save_wav(&samples, 48000, &out)?;

    if let Some(p) = codes_out {
        let mut out_s = String::new();
        for frame in &codes {
            let line: Vec<String> = frame.iter().map(|v| v.to_string()).collect();
            out_s.push_str(&line.join(" "));
            out_s.push('\n');
        }
        std::fs::write(p, out_s).map_err(|e| format!("codes-out: {e}"))?;
    }

    // §Loop cap ruling: the fixed 300 ceiling stands in this phase; the
    // engine's adaptive cap (max_expected_frames formula) lands with the
    // Phase 4 chunker wiring.
    if codes.len() as u32 >= opts.max_frames {
        eprintln!(
            "note: stopped at the {}-frame cap without EOS — likely babble on this text/voice",
            opts.max_frames
        );
    }
    // One frame = 3840 samples @ 48 kHz (§Graphs); audio secs from the true count.
    let secs = samples.len() as f64 / 48000.0;
    println!(
        "RESULT out={} samples={} frames={} secs={secs:.3} rtf={:.2} hwm_kb={}",
        out.display(),
        samples.len(),
        codes.len(),
        t0.elapsed().as_secs_f64() / secs,
        hwm_kb(),
    );
    Ok(())
}

/// Peak RSS (VmHWM) for the gate report, from /proc/self/status (Android).
fn hwm_kb() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1)?.parse().ok())
        })
        .unwrap_or(0)
}
