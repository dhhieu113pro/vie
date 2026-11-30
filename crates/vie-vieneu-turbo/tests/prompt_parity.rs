//! Task 8 parity gate (plan: prompt_parity): for every fixture battery,
//! `phonemize_with_emotions` must reproduce the Colab phonemes byte-for-byte
//! and `build_prompt` must reproduce `prompt_ids.txt` exactly.
//!
//! Voice pack uses a placeholder inline parse here (gguf voice text format:
//! `ref_codes.txt` = one frame per line, 16 ints; `speaker.emb.txt` = one
//! line of 192 comma floats) — Task 9 replaces it with the real parser.

use std::path::{Path, PathBuf};

use vie_vieneu_turbo::{
    build_prompt, load_voice_pack,
    tokenize::phonemize_with_emotions,
    Inventory,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn battery_dir(name: &str) -> PathBuf {
    repo_root()
        .join("crates/vie-vieneu-turbo/tests/fixtures")
        .join(name)
}

fn read(path: &Path) -> String {
    let s = std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    s.trim_end_matches(['\n', '\r']).to_owned()
}

fn sea_g2p_dict() -> PathBuf {
    repo_root().join("third_party/sea-g2p/python/sea_g2p/sea_g2p.bin")
}

fn sea_g2p_lib() {
    if std::env::var_os("SEA_G2P_LIB").is_none() {
        std::env::set_var(
            "SEA_G2P_LIB",
            vieneu_platform::sea_g2p_dylib_path(&repo_root()),
        );
    }
}

const BATTERIES: [&str; 6] = [
    "battery-01", "battery-02", "battery-03", "battery-04", "battery-05", "battery-06",
];

#[test]
fn battery_prompts_match_fixtures() {
    sea_g2p_lib();
    let dir = battery_dir("battery-01");
    let models = repo_root().join("models/vieneu_turbo");
    let inv = Inventory::from_models_dir(&models)
        .unwrap_or_else(|e| panic!("inventory load: {e}"));
    let voice = load_voice_pack(&repo_root().join("models/voices/minh_quan_pro"))
        .unwrap_or_else(|e| panic!("voice pack: {e}"));
    let dict = sea_g2p_dict();

    for name in BATTERIES {
        let d = battery_dir(name);
        let text = read(&d.join("text.txt"));

        let ph = phonemize_with_emotions(&text, &dict)
            .unwrap_or_else(|e| panic!("{name} phonemize: {e}"));
        assert_eq!(ph, read(&d.join("phonemes.txt")), "{name} phonemes diverge");

        let prompt = build_prompt(&ph, &voice, &inv)
            .unwrap_or_else(|e| panic!("{name} build_prompt: {e}"));
        let expected: Vec<i64> = read(&d.join("prompt_ids.txt"))
            .lines()
            .map(|l| l.trim().parse::<i64>().expect("prompt id"))
            .collect();
        assert_eq!(prompt.ids.len(), expected.len(), "{name} prompt length");
        let msg = format!("{name} first divergence");
        let diff = prompt
            .ids
            .iter()
            .zip(&expected)
            .position(|(got, want)| got != want);
        if let Some(at) = diff {
            panic!(
                "{msg} at {at}: got {:?} expected {:?}",
                &prompt.ids[at..(at + 8).min(prompt.ids.len())],
                &expected[at..(at + 8).min(expected.len())],
            );
        }
    }
    let _ = dir;
}
