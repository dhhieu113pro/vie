use vieneu_supertonic::text::{chunk_text, convert_tags, detect_language, preprocess, LANGUAGES};

#[test]
fn converts_app_emotion_tags_to_supertonic_tags() {
    assert_eq!(convert_tags("Tin vui [cười] cho cả nhà."), "Tin vui  <laugh>  cho cả nhà.");
    assert_eq!(convert_tags("[khác]"), " ");
}

#[test]
fn detects_language_by_script() {
    assert_eq!(detect_language("Xin chào"), "vi");
    assert_eq!(detect_language("XIN CHÀO"), "vi");
    assert_eq!(detect_language("こんにちは"), "ja");
    assert_eq!(detect_language("안녕"), "ko");
    assert_eq!(detect_language("Hello"), "en");
}

#[test]
fn preprocess_wraps_lang_and_strips_emoji() {
    assert_eq!(preprocess("Hello...", "en"), "<en>Hello...</en>");
    assert_eq!(preprocess("Hello", "en"), "<en>Hello.</en>");
    assert_eq!(preprocess("Hello 😀", "en"), "<en>Hello.</en>");
}

#[test]
fn chunk_text_splits_sentences_and_cjk_stops() {
    assert_eq!(chunk_text("A. B. C.", 3), vec!["A.", "B.", "C."]);
    // Python also joins CJK sentences that fit under max_len; with 120
    // both short sentences stay in one chunk. A smaller cap forces a split.
    assert_eq!(chunk_text("あ。い。", 2), vec!["あ。", "い。"]);
    // Python len() counts codepoints, not UTF-8 bytes: 11 + 1 + 9 > 12.
    assert_eq!(chunk_text("Tiếng Việt. Xin chào.", 12), vec!["Tiếng Việt.", "Xin chào."]);
}

#[test]
fn language_list_has_all_31_codes() {
    assert_eq!(LANGUAGES.len(), 31);
    for code in ["en", "vi", "ja", "lt"] {
        assert!(LANGUAGES.contains(&code), "missing {code}");
    }
}
