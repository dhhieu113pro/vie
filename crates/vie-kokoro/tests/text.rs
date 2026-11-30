use vieneu_kokoro::assets::load_vocab;
use vieneu_kokoro::text::{chunk_phonemes, phonemize, tokenize, LANGUAGES};

#[test]
fn phonemizes_english_text() {
    let us = phonemize("Hello, world!", "en-us").unwrap();
    assert!(!us.is_empty());
    assert!(us.contains('h'), "en-us phonemes: {us}");
    assert_eq!(phonemize("Hello, world!", "en").unwrap(), us);
}

#[test]
fn british_and_american_differ() {
    let us = phonemize("schedule", "en-us").unwrap();
    let gb = phonemize("schedule", "en-gb").unwrap();
    assert_ne!(us, gb, "en-us {us:?} vs en-gb {gb:?}");
}

#[test]
fn rejects_unsupported_language() {
    assert!(phonemize("hello", "vi").is_err());
    assert!(phonemize("hello", "").is_err());
    assert_eq!(LANGUAGES, ["en", "en-us", "en-gb", "es"]);
}

#[test]
fn tokenize_maps_chars_and_drops_unknown() {
    let vocab = load_vocab();
    let ids = tokenize("hə", &vocab);
    assert_eq!(ids, vec![vocab[&'h'], vocab[&'ə']]);

    // misaki's OOV marker is not in the vocab, so it is dropped, not emitted.
    let ids = tokenize("❓lˈɪli", &vocab);
    assert_eq!(
        ids,
        vec![
            vocab[&'l'],
            vocab[&'ˈ'],
            vocab[&'ɪ'],
            vocab[&'l'],
            vocab[&'i']
        ]
    );

    assert!(tokenize("", &vocab).is_empty());
    assert!(tokenize("❓❓", &vocab).is_empty());
}

#[test]
fn chunks_long_phoneme_runs() {
    let dense = "a".repeat(600);
    let chunks = chunk_phonemes(&dense, 510);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].chars().count(), 510);
    assert_eq!(chunks[1].chars().count(), 90);

    let short = "həlˈO wˈɜɹld";
    assert_eq!(chunk_phonemes(short, 510), vec![short.to_string()]);

    assert!(chunk_phonemes("", 510).is_empty());
    assert!(chunk_phonemes("   ", 510).is_empty());
}

#[test]
fn chunks_prefer_sentence_and_word_boundaries() {
    // A boundary in the second half of the window wins over a hard split.
    let text = format!(
        "{} {}. {}",
        "a".repeat(300),
        "b".repeat(300),
        "c".repeat(100)
    );
    let chunks = chunk_phonemes(&text, 510);
    assert!(chunks.len() >= 2);
    for chunk in &chunks {
        assert!(
            chunk.chars().count() <= 510,
            "chunk too long: {}",
            chunk.chars().count()
        );
        assert!(
            chunk.trim() == chunk,
            "chunk has stray whitespace: {chunk:?}"
        );
    }
    assert_eq!(chunks.concat().replace(' ', ""), text.replace(' ', ""));

    // A space inside the window beats a hard split at max.
    let words = format!("{} {}", "a".repeat(400), "b".repeat(200));
    let chunks = chunk_phonemes(&words, 450);
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], "a".repeat(400));
    assert_eq!(chunks[1], "b".repeat(200));
}
