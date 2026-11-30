use std::error::Error;
use std::path::Path;

use hound::{SampleFormat, WavSpec, WavWriter};
use vie_core::{kokoro::KokoroEngine, OrtEnv};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    let [_, models, output, text] = args.as_slice() else {
        return Err("usage: vie-example-kokoro MODELS_DIR OUTPUT.wav TEXT".into());
    };

    let ort = OrtEnv::from_env()?;
    let mut engine = KokoroEngine::load(&Path::new(models).join("kokoro"), &ort)?;
    let pcm = engine.synthesize(text, Some("af_heart"), None, 1.0)?;
    if pcm.is_empty() {
        return Err("Kokoro returned no audio".into());
    }

    let format = WavSpec {
        channels: 1,
        sample_rate: engine.sample_rate(),
        bits_per_sample: 16,
        sample_format: SampleFormat::Int,
    };
    let mut wav = WavWriter::create(output, format)?;
    for sample in pcm {
        let sample = (sample.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round();
        wav.write_sample(sample as i16)?;
    }
    wav.finalize()?;
    println!("{output}");
    Ok(())
}
