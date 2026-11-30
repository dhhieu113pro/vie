//! Text preprocessing and chunking, ported from cit-voice-studio's
//! `apps/supertonic_engine.py` (Supertone MIT sample-code adaptation).

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

pub const DEFAULT_STEPS: usize = 8;
pub const DEFAULT_SPEED: f32 = 1.05;
pub const CHUNK_SILENCE_S: f32 = 0.3;

/// ISO codes in the order of the reference `LANGUAGES` table.
pub const LANGUAGES: [&str; 31] = [
    "en", "vi", "ja", "ko", "fr", "de", "es", "pt", "it", "ru", "id", "hi", "ar", "tr", "nl",
    "pl", "uk", "sv", "da", "fi", "el", "cs", "sk", "hu", "ro", "bg", "hr", "sl", "et", "lv",
    "lt",
];

pub fn convert_tags(text: &str) -> String {
    let re = Regex::new(r"\[([^\]]*)\]").expect("bracket tag regex");
    re.replace_all(text, |caps: &regex::Captures| {
        let tag = caps[1].trim().to_lowercase();
        match tag.as_str() {
            "cười" => " <laugh> ",
            "thở dài" => " <sigh> ",
            "lấy hơi" => " <breath> ",
            _ => " ",
        }
    })
    .into_owned()
}

pub fn detect_language(text: &str) -> &'static str {
    let vi = Regex::new(r"[ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ]")
        .expect("vietnamese letters regex");
    if vi.is_match(&text.to_lowercase()) {
        return "vi";
    }
    if text.chars().any(|c| ('぀'..='ヿ').contains(&c)) {
        return "ja";
    }
    if text.chars().any(|c| ('가'..='힯').contains(&c) || ('ᄀ'..='ᇿ').contains(&c)) {
        return "ko";
    }
    "en"
}

fn strip_emoji(s: &str) -> String {
    let emoji = Regex::new(concat!(
        "[\u{1f600}-\u{1f64f}\u{1f300}-\u{1f5ff}\u{1f680}-\u{1f6ff}\u{1f700}-\u{1f77f}",
        "\u{1f780}-\u{1f7ff}\u{1f800}-\u{1f8ff}\u{1f900}-\u{1f9ff}\u{1fa00}-\u{1fa6f}",
        "\u{1fa70}-\u{1faff}\u{2600}-\u{26ff}\u{2700}-\u{27bf}",
        "\u{1f1e6}-\u{1f1ff}]+"
    ))
    .expect("emoji regex");
    emoji.replace_all(s, "").into_owned()
}

pub fn preprocess(text: &str, lang: &str) -> String {
    let nfkd: String = text.nfkd().collect();
    let mut s = strip_emoji(&nfkd);
    let replacements = [
        ("–", "-"), ("‑", "-"), ("—", "-"), ("_", " "), ("“", "\""), ("”", "\""),
        ("‘", "'"), ("’", "'"), ("´", "'"), ("`", "'"), ("[", " "), ("]", " "),
        ("|", " "), ("/", " "), ("#", " "), ("→", " "), ("←", " "),
    ];
    for (from, to) in replacements {
        s = s.replace(from, to);
    }
    let symbols = Regex::new(r"[♥☆♡©\\]").expect("symbol regex");
    s = symbols.replace_all(&s, "").into_owned();
    let words = [("@", " at "), ("e.g.,", "for example, "), ("i.e.,", "that is, ")];
    for (from, to) in words {
        s = s.replace(from, to);
    }
    let space_punct = Regex::new(r" ([,.!?;:'])").expect("space punctuation regex");
    s = space_punct.replace_all(&s, "$1").into_owned();
    for q in ['"', '\''] {
        let double: String = [q, q].iter().collect();
        while s.contains(&double) {
            s = s.replace(&double, &q.to_string());
        }
    }
    let whitespace = Regex::new(r"\s+").expect("whitespace regex");
    s = whitespace.replace_all(&s, " ").trim().to_owned();
    let end = Regex::new(r#"[.!?;:,'")\]}…。」』】〉》›»]$"#).expect("sentence end regex");
    if !end.is_match(&s) {
        s.push('.');
    }
    format!("<{lang}>{s}</{lang}>")
}

pub fn chunk_text(text: &str, max_len: usize) -> Vec<String> {
    let paragraphs = Regex::new(r"\n\s*\n+").expect("paragraph regex");
    // Rust regex has no lookbehind: split inclusively after sentence marks,
    // then trim leading whitespace (Python title/abbreviation guards dropped).
    let sentences = Regex::new(r"[.!?。！？]").expect("sentence regex");
    let mut chunks = Vec::new();
    for para in paragraphs.split(text.trim()) {
        let para = para.trim();
        if para.is_empty() {
            continue;
        }
        let mut parts = Vec::new();
        let mut last = 0usize;
        for m in sentences.find_iter(para) {
            parts.push(&para[last..m.end()]);
            last = m.end();
        }
        if last < para.len() {
            parts.push(&para[last..]);
        }
        let mut cur = String::new();
        let mut cur_chars = 0usize;
        for sent in parts.iter().copied().filter(|s| !s.trim().is_empty()) {
            let sent = sent.trim();
            let sent_chars = sent.chars().count();
            if !cur.is_empty() && cur_chars + sent_chars + 1 > max_len {
                chunks.push(cur.trim().to_owned());
                cur = sent.to_owned();
                cur_chars = sent_chars;
            } else if cur.is_empty() {
                cur = sent.to_owned();
                cur_chars = sent_chars;
            } else {
                cur.push(' ');
                cur.push_str(sent);
                cur_chars += sent_chars + 1;
            }
        }
        if !cur.trim().is_empty() {
            chunks.push(cur.trim().to_owned());
        }
    }
    chunks
}
