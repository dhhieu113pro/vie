//! Task 9: voice pack parser (`load_voice_pack`) — gguf/voices text format:
//! `ref_codes.txt` = one frame per line, 16 integers; `speaker.emb.txt` =
//! one line, 192 floats (`audio.cpp` spec wording; §Voice equality).

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use vie_vieneu_turbo::load_voice_pack;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

// Temp dir per call; the content is the pack format, nothing else.
fn malformed_pack(ref_codes: &str, emb: &str) -> PathBuf {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("vieneu-voice-{}-{stamp}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("ref_codes.txt"), ref_codes).unwrap();
    std::fs::write(dir.join("speaker.emb.txt"), emb).unwrap();
    dir
}

fn cleanup(dir: &Path) {
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn happy_path_minh_quan_pro() {
    let v = load_voice_pack(&repo_root().join("models/voices/minh_quan_pro")).expect("load");
    assert_eq!(v.codes.len(), 68, "§Voice equality: 68 reference frames");
    assert!(v.codes.iter().all(|f| f.len() == 16), "16 codes per frame");
    assert_eq!(v.emb.len(), 192, "192-d speaker embedding");
    // Spot-check against the pack bytes (Task 8 parity used the same values).
    assert_eq!(
        v.codes[0],
        [879, 704, 502, 738, 629, 434, 512, 704, 372, 564, 849, 864, 597, 395, 441, 513]
    );
    assert_eq!(v.emb[0], -0.21035901_f32);
    // `meta` path recorded, §Voice equality meta.
    assert!(v.dir.ends_with("minh_quan_pro"), "recorded dir: {:?}", v.dir);
}

#[test]
fn voice_pack_rejects_malformed() {
    // 1: a ref_codes line with only 15 ints
    let d = malformed_pack(
        "547 31 181 82 62 485 750 783 842 666 195 111 633 656 224 741\n1 2 3 4 5 6 7 8 9 10 11 12 13 14 15\n",
        &emb(192),
    );
    let e = load_voice_pack(&d).unwrap_err();
    assert!(e.contains(d.join("ref_codes.txt").display().to_string().as_str()), "names the file: {e}");
    assert!(e.contains("line 2"), "names the line: {e}");
    cleanup(&d);

    // 2: a ref_codes line with a non-integer token
    let d = malformed_pack("x 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16\n", &emb(192));
    let e = load_voice_pack(&d).unwrap_err();
    assert!(e.contains(d.join("ref_codes.txt").display().to_string().as_str()), "names the file: {e}");
    assert!(e.contains("line 1"), "names the line: {e}");
    cleanup(&d);

    // 3: emb with 191 floats
    let d = malformed_pack(
        "879 704 502 738 629 434 512 704 372 564 849 864 597 395 441 513\n",
        &emb(191),
    );
    let e = load_voice_pack(&d).unwrap_err();
    assert!(e.contains(d.join("speaker.emb.txt").display().to_string().as_str()), "names the file: {e}");
    assert!(e.contains("192") && e.contains("191"), "states 192 vs 191: {e}");
    cleanup(&d);
}

fn emb(n: usize) -> String {
    (0..n - 1).map(|i| format!("{}.5", i)).collect::<Vec<_>>().join(",") + &format!(",{}.5", n - 1) + ""
}
