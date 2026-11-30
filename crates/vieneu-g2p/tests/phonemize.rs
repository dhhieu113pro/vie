use std::path::PathBuf;

use vieneu_g2p::{normalize, phonemize, punc_norm};

fn dict() -> PathBuf {
    set_lib();
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../third_party/sea-g2p/python/sea_g2p/sea_g2p.bin")
}

fn set_lib() {
    if std::env::var_os("SEA_G2P_LIB").is_none() {
        std::env::set_var(
            "SEA_G2P_LIB",
            vieneu_platform::sea_g2p_dylib_path(&PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")),
        );
    }
}

#[test]
fn phonemizes_vietnamese() {
    // Punc enabled: mirrors the Vieneu chain (phonemize_text.py:106-113, punc_norm=True).
    // For a terminal-`.` sentence the forced-period rule must not change the output.
    let out = phonemize("Xin chào.", &dict(), true).expect("phonemize should succeed");
    // Corrected to the library's actual output (header/README print no "Xin chào" example).
    assert_eq!(out, "sˈin tʃˈaː2w.");
}

#[test]
fn normalizes_decimal_number() {
    let out = normalize("68,5", &dict()).expect("normalize should succeed");
    // Actual output: 68 = "sáu mươi tám" (tens form), not the bare digit reading.
    assert_eq!(out, "sáu mươi tám phẩy năm");
}

#[test]
fn punc_norm_forces_single_terminal_period() {
    // Header rule, verbatim: "a sentence under five words is forced to end in
    // exactly one \".\"". No worked example in header or README, so the expected
    // value is the library's actual behaviour for a four-word, punctuation-free
    // sentence (short strings like this are what chunk boundaries settle on).
    set_lib();
    let out = punc_norm("Tỉ lệ giải ngân").expect("punc_norm should succeed");
    assert_eq!(out, "Tỉ lệ giải ngân.");
}
