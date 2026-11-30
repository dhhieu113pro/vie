//! Multi-chunk pre-split (plan Task 12b, `chunk_phonemes`).
//!
//! Verbatim port of the vienéu v3 production chunker cascade, run at the
//! plan's options (target 200 phoneme-chars, chunks < 20 join a neighbour —
//! the plan overring Python's `max_chars=256` / `min_chunk_chars=20`→min 20;
//! `_tail_slack` keeps its own 15 / `max//8`):
//! `normalize_to_chunks` (phonemize_text.py:264-281) → `_normalized_sentences_by_para`
//! → `split_into_sentences` (core_utils.py:300-318, `_scan_sentences` :264-298)
//! → `pack_sentences_into_chunks` (core_utils.py:450-493, minor punct via
//! `RE_MINOR_PUNCT`, `_fits` :344-350, `_split_long_part` :404-441,
//! `_balanced_cut` + the number-word rule `_NUMBER_WORDS`/`:399` and
//! `_is_number_word` :367-371) → `_merge_short_chunks` (phonemize_text.py:87-121).
//! NOT exercised by the Phase 0+1 gate (multi-chunk synthesis arrives in
//! Phase 4; this phase's `synthesize` errors on multi-chunk input).
//!
//! No regex crate: every pattern is a char scan in source order —
//! `RE_NEWLINE` `\r\n`-runs, `RE_TOKEN_KEEP_EN` `<en>…</en>|\S+`,
//! `RE_MINOR_PUNCT`, `_EMOTION_TOKEN_RE`.

/// Plan Task 12b options.
const MAX_CHARS: usize = 200;
const MIN_CHARS: usize = 20;
/// Short-left threshold for natural (connective-word) cuts: `max_chars // 3`
/// (core_utils.py `_split_long_part`).
const TAIL_SLACK_LIMIT: usize = 15;

/// Boundary kind between consecutive chunks (Python
/// `normalize_to_chunks_v3_with_gaps` `"para"/"sentence"/"minor"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GapKind {
    /// Cross-paragraph boundary — the longest pause (0.70 s).
    Para,
    /// Sentence-final punctuation (`.!?…`) — 0.50 s.
    Sentence,
    /// Minor punctuation (`,`/`:`/…) — the shortest pause (0.30 s).
    Minor,
}

pub fn chunk_phonemes(phonemes: &str) -> Vec<String> {
    chunk_phonemes_with_gaps(phonemes).0
}

/// Like `chunk_phonemes` but also returns the boundary kind after each chunk
/// (`kinds.len() == chunks.len() - 1`; the kind describes the gap AFTER
/// `chunks[i]`). Feeds the engine's per-chunk pause padding (`V3_GAP_SILENCE`).
pub fn chunk_phonemes_with_gaps(phonemes: &str) -> (Vec<String>, Vec<GapKind>) {
    let mut texts: Vec<String> = Vec::new();
    // `paras[i]` — true when the boundary between texts[i] and texts[i+1] is a
    // paragraph break; within-paragraph gaps are reclassified below from the
    // left chunk's final punctuation.
    let mut paras: Vec<bool> = Vec::new();
    for para in phonemes.split(|c| c == '\n' || c == '\r') {
        let sentences = split_into_sentences(para);
        if sentences.is_empty() {
            continue;
        }
        if !texts.is_empty() {
            paras.push(true); // boundary with the previous paragraph
        }
        for (j, ch) in pack_sentences_into_chunks(sentences, MAX_CHARS).into_iter().enumerate() {
            if j > 0 {
                paras.push(false);
            }
            texts.push(ch);
        }
    }
    // `_classify_gap` on the final chunk text (boundary AFTER texts[i]).
    let mut kinds: Vec<GapKind> = paras
        .iter()
        .enumerate()
        .map(|(i, &para)| {
            if para {
                GapKind::Para
            } else if classify_sentence_end(&texts[i]) {
                GapKind::Sentence
            } else {
                GapKind::Minor
            }
        })
        .collect();
    merge_short_chunks(&mut texts, &mut kinds, MIN_CHARS);
    (texts, kinds)
}

fn classify_sentence_end(chunk: &str) -> bool {
    chunk.trim_end().chars().last().map(|c| ".!?".contains(c)).unwrap_or(false)
}

// ── `split_into_sentences` (core_utils.py:300-318) ──────────────────────────

const SENT_END: [char; 4] = ['.', '!', '?', '…'];
/// `_OPEN_TO_CLOSE` (:30-37, single plus symmetric straight quote; `'` and `’`
/// deliberately omitted — they are contractions letters).
fn is_opener(c: char) -> bool {
    matches!(c, '(' | '[' | '{' | '“' | '‘' | '«' | '‹' | '「' | '『')
}
fn is_closer(c: char) -> bool {
    matches!(c, ')' | ']' | '}' | '”' | '’' | '»' | '›' | '」' | '』')
}
/// `_TRAILING_CLOSE` — closers clinging right after a sentence end.
fn is_trailing_close(c: char) -> bool {
    is_closer(c) || c == '"' || c == '\'' || c == '’' || c == '”'
}
/// Length counts in unicode code points, same as Python `len`.
fn chars_len(s: &str) -> usize {
    s.chars().count()
}

fn strip_join(cs: &[char]) -> Option<String> {
    let s: String = cs.iter().collect();
    let t = s.trim();
    if t.is_empty() {
        None
    } else {
        Some(t.to_owned())
    }
}

/// `_scan_sentences` (:264-298): cut at `.!?…` outside brackets/quotes and
/// never between a period and a digit ("3.5"). Unbalanced brackets or a stray
/// straight quote → rescan ignoring the quote/bracket state (`quote_aware=False`).
fn split_into_sentences(text: &str) -> Vec<String> {
    let (sentences, balanced) = scan_sentences(text, true);
    if balanced {
        return sentences;
    }
    scan_sentences(text, false).0
}

fn scan_sentences(text: &str, quote_aware: bool) -> (Vec<String>, bool) {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let mut sentences: Vec<String> = Vec::new();
    let (mut start, mut i) = (0usize, 0usize);
    let mut depth = 0usize;
    let mut in_quote = false;
    while i < n {
        let ch = cs[i];
        if quote_aware && ch == '"' {
            in_quote = !in_quote;
        } else if quote_aware && is_opener(ch) {
            depth += 1;
        } else if quote_aware && is_closer(ch) {
            depth = depth.saturating_sub(1);
        } else if SENT_END.contains(&ch) && depth == 0 && !in_quote {
            let mut j = i + 1;
            while j < n && SENT_END.contains(&cs[j]) {
                j += 1;
            }
            while j < n && is_trailing_close(cs[j]) {
                j += 1;
            }
            // Only a sentence boundary when followed by whitespace or EOS.
            if j >= n || cs[j].is_whitespace() {
                if let Some(s) = strip_join(&cs[start..j]) {
                    sentences.push(s);
                }
                start = j;
                i = j;
                continue;
            }
            i = j;
            continue;
        }
        i += 1;
    }
    if start < n {
        if let Some(s) = strip_join(&cs[start..]) {
            sentences.push(s);
        }
    }
    (sentences, depth == 0 && !in_quote)
}

// ── `pack_sentences_into_chunks` (core_utils.py:450-493) ────────────────────

/// `_tail_slack(len)` / `_fits` (:344-352): the cap is relative — a suffix
/// short enough to ride the slack merges into the open chunk even when over.
fn fits(cur: usize, add: usize, max_chars: usize) -> bool {
    let total = if cur != 0 { cur + 1 + add } else { add };
    let slack = TAIL_SLACK_LIMIT.min(max_chars / 8);
    total <= max_chars || (add <= slack && total <= max_chars + slack)
}

fn pack_sentences_into_chunks(sentences: Vec<String>, max_chars: usize) -> Vec<String> {
    let mut final_chunks: Vec<String> = Vec::new();
    let mut buffer = String::new();
    for sentence in sentences {
        let s = sentence.trim();
        if s.is_empty() {
            continue;
        }
        if chars_len(s) > max_chars {
            if !buffer.is_empty() {
                final_chunks.push(buffer.trim().to_owned());
                buffer.clear();
            }
            // `RE_MINOR_PUNCT` `(?<=[,;:–—-])\s+`: cut after the whitespace run.
            for part in minor_punct_split(s) {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }
                if fits(chars_len(&buffer), chars_len(part), max_chars) {
                    push_join(&mut buffer, part);
                } else {
                    if !buffer.is_empty() {
                        final_chunks.push(buffer.trim().to_owned());
                        buffer.clear();
                    }
                    buffer.push_str(part);
                    if chars_len(&buffer) > max_chars {
                        let pieces = split_long_part(&buffer, max_chars);
                        let last = pieces
                            .last()
                            .cloned()
                            .unwrap_or_default();
                        for p in pieces.iter().take(pieces.len().saturating_sub(1)) {
                            final_chunks.push(p.trim().to_owned());
                        }
                        buffer.clear();
                        buffer.push_str(&last);
                    }
                }
            }
        } else if !buffer.is_empty() && !fits(chars_len(&buffer), chars_len(s), max_chars) {
            final_chunks.push(buffer.trim().to_owned());
            buffer.clear();
            buffer.push_str(s);
        } else {
            push_join(&mut buffer, s);
        }
    }
    if !buffer.trim().is_empty() {
        final_chunks.push(buffer.trim().to_owned());
    }
    final_chunks.into_iter().filter(|c| !c.is_empty()).collect()
}

fn push_join(buffer: &mut String, part: &str) {
    if !buffer.is_empty() {
        buffer.push(' ');
    }
    buffer.push_str(part);
}

/// `RE_MINOR_PUNCT` split, consuming the whitespace run after a minor punct.
fn minor_punct_split(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let is_minor = |c: char| matches!(c, ',' | ';' | ':' | '-' | '–' | '—');
    let mut parts: Vec<String> = Vec::new();
    let (mut start, mut i) = (0usize, 0usize);
    while i < n {
        if i > 0 && is_minor(cs[i - 1]) && cs[i].is_whitespace() {
            let mut j = i;
            while j < n && cs[j].is_whitespace() {
                j += 1;
            }
            parts.push(cs[start..i].iter().collect());
            start = j;
            i = j;
        } else {
            i += 1;
        }
    }
    parts.push(cs[start..].iter().collect());
    parts
}

// ── long part word-splitting (core_utils.py:355-441) ────────────────────────

const CONN_WORDS: [&str; 12] = ["và", "nhưng", "hoặc", "song", "rồi", "nên", "vì", "nếu", "khi", "để", "do", "bởi"];

/// `("sau", "khi")`-style two-word connectives are ONE token, cut before the
/// pair — hard rule, never inside or right after the first word.
const CONN_PAIRS: [(&str, &str); 16] = [
    ("sau", "khi"), ("trước", "khi"), ("trong", "khi"), ("mỗi", "khi"),
    ("đến", "khi"), ("tới", "khi"), ("cho", "nên"), ("cho", "đến"),
    ("bởi", "vì"), ("nếu", "như"), ("tuy", "nhiên"), ("thế", "nhưng"),
    ("vì", "vậy"), ("vì", "thế"), ("do", "đó"), ("sau", "đó"),
];

/// `_NUMBER_WORDS` (:358-364): cutting between two of these splits a number.
const NUMBER_WORDS: [&str; 25] = [
    "không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "sáu", "bảy", "tám", "chín",
    "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "linh", "lẻ", "phẩy", "chấm",
];

fn conn_key(token: &str) -> String {
    token
        .trim_matches(|c| "\"'“”‘’()[]«»…".contains(c))
        .to_lowercase()
}

fn is_number_word(token: &str) -> bool {
    let key = conn_key(token);
    NUMBER_WORDS.contains(&key.as_str()) || key.chars().all(|c| c.is_ascii_digit())
}

fn span_len(words: &[String], start: usize, end: usize) -> usize {
    if end <= start {
        return 0;
    }
    words[start..end].iter().map(|w| chars_len(w)).sum::<usize>() + (end - start - 1)
}

fn in_conn_pair(prev: &str, key: &str) -> bool {
    CONN_PAIRS.iter().any(|&(a, b)| prev == a && key == b)
}

/// `_balanced_cut` (:373-402): pick `end` with the left span nearest `target` —
/// natural (connective-ahead) cuts win with the left side ≥ `min_left`; then
/// plain cuts, never inside a conn pair and never between two number words;
/// forced cuts back off a conn pair. `d` ties keep the earlier boundary.
fn balanced_cut(words: &[String], start: usize, target: f64, max_chars: usize, min_left: usize) -> usize {
    let mut best_nat: Option<(f64, usize)> = None;
    let mut best_plain: Option<(f64, usize)> = None;
    let mut end_cap = start + 1;
    for j in start + 1..words.len() {
        let left = span_len(words, start, j);
        if left > max_chars {
            break;
        }
        end_cap = j;
        let key = conn_key(&words[j]);
        let prev = conn_key(&words[j - 1]);
        let nxt = if j + 1 < words.len() { conn_key(&words[j + 1]) } else { String::new() };
        let d = (left as f64 - target).abs();
        let inside_pair = in_conn_pair(&prev, &key);
        let natural = !prev
            .is_empty()
            && (CONN_WORDS.contains(&key.as_str())
                || CONN_PAIRS.iter().any(|&(a, b)| key == a && nxt == b))
            && !CONN_WORDS.contains(&prev.as_str());
        if natural && !inside_pair && left >= min_left
            && best_nat.map_or(true, |(bd, _)| d < bd)
        {
            best_nat = Some((d, j));
        }
        let plain_ok = !inside_pair && !(is_number_word(&words[j - 1]) && is_number_word(&words[j]));
        if plain_ok && best_plain.map_or(true, |(bd, _)| d < bd) {
            best_plain = Some((d, j));
        }
    }
    if let Some((_, j)) = best_nat {
        return j;
    }
    if let Some((_, j)) = best_plain {
        return j;
    }
    let mut end = end_cap;
    while end > start + 1 && in_conn_pair(&conn_key(&words[end - 1]), &conn_key(&words[end])) {
        end -= 1;
    }
    end
}

/// `_split_long_part` (:404-441): ceil(devide) into `k = ceil(len/max)` pieces,
/// each aiming for `len/k` at the nearest legal cut; connective cuts need the
/// left side ≥ `max//3`; the leftover under the slack folds into the previous
/// piece even when over the cap (`_fits` relative cap).
fn split_long_part(part: &str, max_chars: usize) -> Vec<String> {
    let words = tokenize_keep_en(part);
    let min_left = max_chars / 3;
    let mut pieces: Vec<String> = Vec::new();
    let mut start = 0usize;
    while start < words.len() {
        let rest = span_len(&words, start, words.len());
        if rest <= max_chars {
            pieces.push(words[start..].join(" "));
            break;
        }
        let mut full = start + 1;
        while full < words.len() && span_len(&words, start, full + 1) <= max_chars {
            full += 1;
        }
        if fits(span_len(&words, start, full), span_len(&words, full, words.len()), max_chars) {
            pieces.push(words[start..].join(" "));
            break;
        }
        let n_pieces = rest.div_ceil(max_chars);
        let end = balanced_cut(&words, start, rest as f64 / n_pieces as f64, max_chars, min_left);
        pieces.push(words[start..end].join(" "));
        start = end;
    }
    pieces
}

/// `RE_TOKEN_KEEP_EN` `<en>.*?</en>|\S+` (case-insensitive, `.*?` spans
/// whitespace): en-span tokens stay whole; otherwise a non-space run.
fn tokenize_keep_en(text: &str) -> Vec<String> {
    let cs: Vec<char> = text.chars().collect();
    let n = cs.len();
    let starts_en = |i: usize| {
        i + 3 < n
            && cs[i] == '<'
            && cs[i + 1] == 'e'
            && cs[i + 2] == 'n'
            && cs[i + 3] == '>'
    };
    let find_close = |i: usize| {
        (i..n - 5 + 1)
            .find(|&k| {
                cs[k] == '<' && cs[k + 1] == '/' && cs[k + 2] == 'e' && cs[k + 3] == 'n' && cs[k + 4] == '>'
            })
            .map(|k| k)
    };
    let mut words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if cs[i].is_whitespace() {
            i += 1;
            continue;
        }
        if starts_en(i) {
            if let Some(k) = find_close(i + 4) {
                words.push(cs[i..=k + 4].iter().collect());
                i = k + 5;
                continue;
            }
        }
        let j = i;
        while i < n && !cs[i].is_whitespace() {
            i += 1;
        }
        words.push(cs[j..i].iter().collect());
    }
    words
}

// ── `_merge_short_chunks` (phonemize_text.py:87-121) ────────────────────────

/// `_effective_len`: emotion tokens count as characters but not letters.
fn effective_len(chunk: &str) -> usize {
    let mut out = String::with_capacity(chunk.len());
    let cs: Vec<char> = chunk.chars().collect();
    let n = cs.len();
    let mut i = 0usize;
    while i < n {
        // `<|emotion_\d+|>` → one space marker, mirrors the regex substitute.
        if cs[i] == '<' && i + 1 < n && cs[i + 1] == '|' {
            let mut k = i + 2;
            while k + 1 < n && !(cs[k] == '|' && cs[k + 1] == '>') {
                k += 1;
            }
            if k + 1 < n && cs[k] == '|' && cs[k + 1] == '>' {
                out.push(' ');
                i = k + 2;
                continue;
            }
        }
        out.push(cs[i]);
        i += 1;
    }
    chars_len(out.trim())
}

/// Merge-side preference mirrors the pre-gap-port tuple: a `Sentence`
/// boundary invites merging (soft), `Minor`/`Para` resist (hard) — same
/// truth table as the old (hard-boundary) bool vector.
fn is_merge_barrier(kind: &GapKind) -> bool {
    !matches!(kind, GapKind::Sentence)
}

fn merge_short_chunks(texts: &mut Vec<String>, kinds: &mut Vec<GapKind>, min_chars: usize) {
    while texts.len() > 1 {
        let short: Vec<usize> = (0..texts.len())
            .filter(|&i| effective_len(&texts[i]) < min_chars)
            .collect();
        if short.is_empty() {
            break;
        }
        let i = short
            .iter()
            .copied()
            .min_by_key(|&k| effective_len(&texts[k]))
            .unwrap();
        // Side choice: prefer the non-"para" boundary, then the SHORTER
        // neighbour (`-len` in the Python tuple); a tie falls to "R" (the
        // title glues onto what follows).
        let r = i < texts.len() - 1;
        let l = i > 0;
        let rv = if r {
            (!is_merge_barrier(&kinds[i]), texts[i + 1].chars().count())
        } else {
            (false, usize::MAX)
        };
        let lv = if l {
            (!is_merge_barrier(&kinds[i - 1]), texts[i - 1].chars().count())
        } else {
            (false, usize::MAX)
        };
        let side = if r && l {
            if rv.0 != lv.0 {
                if rv.0 { b'R' } else { b'L' }
            } else if rv.1 != lv.1 {
                if rv.1 < lv.1 { b'R' } else { b'L' }
            } else {
                b'R'
            }
        } else if r {
            b'R'
        } else {
            b'L'
        };        if side == b'R' {
            let merged = format!("{} {}", texts[i], texts[i + 1]);
            texts[i] = merged;
            texts.remove(i + 1);
            let _ = kinds.remove(i);
        } else {
            let cur = texts.remove(i);
            let merged = format!("{} {}", texts[i - 1], cur);
            texts[i - 1] = merged;
            let _ = kinds.remove(i - 1);
        }
    }
}
