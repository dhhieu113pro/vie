//! Task 12b: phoneme chunker — the brief's four rules, offline logic only.
//! The port source is quoted in `INVENTORY.md` §Chunk (v3 cascade,
//! vieneu_utils/core_utils.py + phonemize_text.py), at the brief's options
//! (target 200 phoneme-chars, chunks < 20 join a neighbour).

use vie_vieneu_turbo::chunk_phonemes;

fn sentence(words: &[&str]) -> String {
    let mut s = words.join(" ");
    s.push('.');
    s
}

/// 250 phoneme-chars with two sentences → two chunks, first ≤ 200, both ≥ 20.
#[test]
fn two_sentences_under_cap_make_two_chunks() {
    let s1 = sentence(&vec!["bcd"; 50]); // 200 chars, ≤ 200 → own chunk
    let s2 = sentence(&vec!["hgh"; 33]); // 100 chars
    assert!(s1.chars().count() == 200 && s2.chars().count() > 20);
    let text = format!("{s1} {s2}");
    let chunks = chunk_phonemes(&text);
    assert_eq!(chunks, vec![s1, s2], "two capped sentences pack separately");
    assert!(chunks.iter().all(|c| c.chars().count() >= 20));
    assert!(chunks[0].chars().count() <= 200);
}

/// One sentence 150 chars → single untouched chunk.
#[test]
fn single_sentence_stays_untouched() {
    let s = sentence(&vec!["bcd"; 50]);
    assert_eq!(chunk_phonemes(&s), vec![s.clone()]);
}

/// A 30-char chunk that would be alone < 20 after a cut joins its neighbour:
/// no chunk under 20 ever returns.
#[test]
fn short_chunk_joins_neighbour() {
    let s1 = sentence(&vec!["bcd"; 4]); // 16 chars < 20
    assert!(s1.chars().count() < 20);
    // Long sentence with 3 minor-punct separators → 4 parts, each ≤ 200.
    let mut s2 = String::new();
    for sep in [",", ",", ","] {
        let mut p = vec!["cde"; 20].join(" ");
        p.push_str(sep);
        s2.push_str(&p);
        s2.push(' ');
    }
    let s2 = format!("{}.", s2.trim_end());
    assert!(s2.chars().count() > 200, "{}", s2.chars().count());
    let chunks = chunk_phonemes(&format!("{s1} {s2}"));
    assert!(
        chunks.iter().all(|c| c.chars().count() >= 20),
        "a.short(16).long…: {chunks:?}"
    );
    assert_eq!(chunks.len(), 2, "{chunks:?}");
    assert!(
        chunks[0].starts_with("bcd bcd bcd bcd"),
        "the short sentence merged into its right neighbour, punct stripped: {:?}",
        chunks[0]
    );
}

/// Never a cut between two number words — 30 non-number words (149 chars),
/// then an 8-word number run spilling past the session's target cut, then
/// non-number words. The nearest-to-target boundary (d = 0.5 chars) falls
/// *inside* the number run; a faithful `_balanced_cut` (the number rule,
/// core_utils.py :399) must throw that away and cut at the legal boundary.
#[test]
fn never_cuts_between_number_words() {
    let mut words = vec!["bcde"; 30];
    words.extend(vec!["hai"; 8]);
    words.extend(vec!["bcde"; 25]);
    let long = sentence(&words);
    assert!(long.chars().count() > 200, "{}", long.chars().count());
    let chunks = chunk_phonemes(&long);
    assert!(chunks.len() >= 2, "{chunks:?} (sentence should split)");

    const NUMBER: [&str; 25] = [
        "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín",
        "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "linh", "lẻ", "phẩy", "chấm",
    ];
    let is_num = |w: &str| {
        let k = w.trim_matches(|c| "\"'“”‘’()[]«»…".contains(c)).to_lowercase();
        NUMBER.contains(&k.as_str()) || k.chars().all(|c| c.is_ascii_digit())
    };
    for pair in chunks.windows(2) {
        let left_last = pair[0]
            .trim_end_matches(['.', '!', '?', '.'])
            .split_whitespace()
            .last()
            .unwrap_or("");
        let right_first = pair[1].split_whitespace().next().unwrap_or("");
        assert!(
            !(is_num(left_last) && is_num(right_first)),
            "cut between two number words: {left_last:?} | {right_first:?}\n{chunks:?}"
        );
    }
}

/// Test that words like "internet" are NOT split mid-word
#[test]
fn internet_word_not_split() {
    // This simulates phonemes for "internet" repeated many times
    // Each "internet" in phonemes = "ˈɪntɚnˌɛt." (10 chars with period)
    let phonemes = "ˈɪntɚnˌɛt. ".repeat(22).trim_end().to_string();
    assert!(phonemes.chars().count() > 200, "Should exceed 200: {}", phonemes.chars().count());

    let chunks = chunk_phonemes(&phonemes);
    println!("\nChunks ({}):", chunks.len());
    for (i, chunk) in chunks.iter().enumerate() {
        println!("  Chunk {} ({} chars): '{}'", i+1, chunk.chars().count(), chunk);
    }

    // Verify no chunk ends mid-word (no partial "ˈɪntɚnˌɛt")
    for chunk in &chunks {
        let words: Vec<&str> = chunk.split_whitespace().collect();
        for word in words {
            assert!(word.ends_with('.'), "Word should end with period: {}", word);
            assert!(word.starts_with('ˈ'), "Word should start with stress marker: {}", word);
        }
    }

    // Should have exactly 2 chunks (balanced split)
    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0].split_whitespace().count() + chunks[1].split_whitespace().count(), 22);
}

#[test]
fn debug_phoneme_output() {
    use vie_vieneu_turbo::tokenize::phonemize_with_emotions;
    use std::env;
    let dict_path = env::var_os("SEA_G2P_BIN")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| vieneu_platform::repo_root().join("models/sea_g2p.bin"));

    let text = "Xin chào và chào mừng đến với Termux Studio. Giọng đọc này chạy hoàn toàn trên thiết bị của bạn, không cần kết nối internet. Hãy chọn ngôn ngữ và một giọng đọc, rồi nhấn nút tạo để nghe thử.";

    match phonemize_with_emotions(text, &dict_path) {
        Ok(phonemes) => {
            println!("\nText: '{}'", text);
            println!("Text length: {} chars", text.chars().count());
            println!("Phonemes ({} chars): '{}'", phonemes.chars().count(), phonemes);
        }
        Err(e) => println!("Error: {}", e),
    }
}

#[test]
fn gap_kinds_match_boundary_types() {
    use vie_vieneu_turbo::{chunk_phonemes_with_gaps, GapKind};
    // Two paragraph breaks; each para ≥ min_chars so nothing merges.
    let para = "mˈəː4 tʃˈuːd kwb. ɡʊd tʃˈoɪs fˈɔː ʌv ɛvri wˈʌn bɪkˈɔːz.".to_string();
    let (chunks, kinds) = chunk_phonemes_with_gaps(&format!("{para}\n{para}\n{para}"));
    assert_eq!(chunks.len(), 3, "three paragraphs stay three chunks");
    assert_eq!(kinds, vec![GapKind::Para, GapKind::Para]);
    // Sentence-final punctuation between two long chunks → Sentence… but the
    // acoustic boundary `. ` after a packed pair reclassifies as Sentence.
    let s1 = "ˈɑːbɹˈkædˈ_ability. ".repeat(9).trim_end().to_string();
    let (chunks, kinds) = chunk_phonemes_with_gaps(&format!("{s1} {s1}"));
    if chunks.len() > 1 {
        assert_eq!(kinds.len(), chunks.len() - 1);
        assert!(kinds.iter().all(|k| !matches!(k, GapKind::Para)), "same paragraph");
    }
    // Minor punctuation inside one over-long sentence → Minor gaps.
    let minor = "kwb wwb zwb cwb d.wwb ".repeat(20).trim_end().to_string();
    let (chunks, kinds) = chunk_phonemes_with_gaps(&minor);
    if chunks.len() > 1 {
        assert!(
            kinds.iter().all(|k| matches!(k, GapKind::Minor)),
            "no sentence end → minor gaps: {kinds:?}"
        );
    }
}

#[test]
fn emotion_bracket_cues_map_to_tokens() {
    use vie_vieneu_turbo::tokenize::phonemize_with_emotions;
    let dict_path = std::env::var_os("SEA_G2P_BIN")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| vieneu_platform::repo_root().join("models/sea_g2p.bin"));
    // the g2p dylib loader is env-driven; tests must not depend on the shell
    let lib = std::env::var_os("SEA_G2P_LIB").unwrap_or_else(|| {
        vieneu_platform::sea_g2p_dylib_path(&vieneu_platform::repo_root()).into_os_string()
    });
    std::env::set_var("SEA_G2P_LIB", lib);
    for (text, want) in [
        ("Xin chào [cười] các bạn.", "<|emotion_1|>"),
        ("[hắng giọng] Bắt đầu nào!", "<|emotion_3|>"),
        ("Tôi rất vui [cười] và [thở dài] hơi buồn.", "<|emotion_2|>"),
        ("[Cười] hoa cả mắt.", "<|emotion_1|>"),   // capital C → lowered
        ("[cuoi] Git test.", "<|emotion_1|>"),      // ascii variant
    ] {
        let p = phonemize_with_emotions(text, &dict_path)
            .unwrap_or_else(|e| panic!("phonemize failed for {text:?}: {e}"));
        println!("{text:?} -> {p}");
        assert!(p.contains(want), "{text:?}: missing {want}: got {p}");
        assert!(!p.contains("[cười]") && !p.contains("[cuoi]"), "cue not spoken verbatim: {p}");
    }
}

/// "Đọc văn bản" long-paragraph contract: no punctuation is ever dropped at
/// chunk boundaries — sentence marks stay inside their chunk (prosody) and
/// the boundary inserts a pause instead. Count every mark across the parts.
#[test]
fn punct_survives_chunk_boundaries() {
    use vie_vieneu_turbo::{chunk_phonemes_with_gaps, GapKind};
    // para 1 = three sentences long enough to pack as [s1+s2] then [s3] →
    // a Sentence gap between them and a Para gap before the second paragraph
    let text = "Tục ngữ có câu: Đi một ngày đàng học một sàng khôn, nghe loài \
                vật dạy ta đường khôn, không học được, nên ta cũng học mấy \
                tiếng loài vật, còn biết ít nhiều. \
                Kiến thức ở đời là vô biên vô tận, mà đời người có bao nhiêu \
                năm, học sao cho đủ, tốt nhất là học chăm chỉ, học mọi nơi, \
                học từ vạn vật. \
                Người xưa khuyên ta hãy tận dụng mọi hoàn cảnh mà học hành.\n\
                Đoạn hai bắt đầu ở đây — dấu gạch ở đây, chấm kết thúc đoạn.";
    let (parts, gaps) = chunk_phonemes_with_gaps(&text);
    assert!(parts.len() > 2, "para1 must split internally: {parts:?}");
    // every comma/period/!/?:;— lands in some part — none lost at a boundary
    for mark in [',', '.', '!', '?', ':', '—', ';'] {
        let input = text.matches(mark).count();
        let kept: usize = parts.iter().map(|p| p.matches(mark).count()).sum();
        assert_eq!(kept, input, "mark {mark:?} lost at a chunk boundary");
    }
    // rejoining the parts keeps every non-whitespace character
    let strip = |s: &str| s.chars().filter(|c| !c.is_whitespace()).collect::<String>();
    let rejoined: String = parts.join(" ");
    assert_eq!(strip(&rejoined), strip(&text), "chunking ate text at a boundary");
    // mid-paragraph sentence boundary → Sentence pause; before para 2 → Para
    assert_eq!(gaps.first(), Some(&GapKind::Sentence), "gaps: {gaps:?}");
    assert!(gaps.contains(&GapKind::Para), "gaps: {gaps:?}");
    assert_eq!(gaps.len(), parts.len() - 1, "one gap per boundary");
    for g in &gaps {
        assert!(matches!(g, GapKind::Para | GapKind::Sentence | GapKind::Minor));
    }
}
