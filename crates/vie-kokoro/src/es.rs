//! Rule-based Spanish grapheme-to-phoneme, following espeak-ng `es` IPA — the
//! phoneme set Kokoro's Spanish voices were trained with. No dictionary, no
//! model, no C/GPL dependency.
//!
//! espeak-ng itself is only a development-time oracle for the tests; it is not
//! linked or shipped. Secondary stress (`ˌ`) and a couple of lexical allophones
//! are deliberately not reproduced.

#[derive(Clone)]
struct Piece {
    text: String,
    /// The letter this piece came from, used for glide and nucleus decisions.
    letter: char,
    /// Index of the source letter in the normalized word (for written accents).
    src: usize,
    vowel: bool,
    accented: bool,
    /// A word-final `y` attaches to the preceding nucleus instead of starting one.
    glide: bool,
}

fn push(
    out: &mut Vec<Piece>,
    text: &str,
    letter: char,
    src: usize,
    vowel: bool,
    accented: bool,
    glide: bool,
) {
    out.push(Piece {
        text: text.to_owned(),
        letter,
        src,
        vowel,
        accented,
        glide,
    });
}

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'ü')
}

fn is_weak(c: char) -> bool {
    matches!(c, 'i' | 'u')
}

fn is_strong(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'o')
}

/// Strip written accents, remembering which letter carried the stress.
fn decompose(word: &str) -> (Vec<char>, Option<usize>) {
    let mut chars = Vec::new();
    let mut accent = None;
    for c in word.chars() {
        let plain = match c {
            'á' | 'Á' => Some('a'),
            'é' | 'É' => Some('e'),
            'í' | 'Í' => Some('i'),
            'ó' | 'Ó' => Some('o'),
            'ú' | 'Ú' => Some('u'),
            _ => None,
        };
        if plain.is_some() {
            accent = Some(chars.len());
        }
        chars.push(plain.unwrap_or(c.to_ascii_lowercase()));
    }
    (chars, accent)
}

fn prev_text(out: &[Piece]) -> Option<&str> {
    out.last().map(|p| p.text.as_str())
}

fn g_sound(out: &[Piece]) -> &'static str {
    match prev_text(out) {
        None | Some("n") | Some("ŋ") | Some("m") => "ɡ",
        _ => "ɣ",
    }
}

fn b_sound(out: &[Piece]) -> &'static str {
    match prev_text(out) {
        None | Some("n") | Some("ŋ") | Some("m") => "b",
        _ => "β",
    }
}

fn d_sound(out: &[Piece], final_letter: bool) -> &'static str {
    if final_letter {
        return "d";
    }
    match prev_text(out) {
        None | Some("n") | Some("l") | Some("m") => "d",
        _ => "ð",
    }
}

fn r_sound(out: &[Piece]) -> &'static str {
    match prev_text(out) {
        None | Some("l") | Some("n") | Some("s") | Some("ŋ") => "r",
        _ => "ɾ",
    }
}

fn at(chars: &[char], i: usize, n: usize) -> Option<char> {
    chars.get(i + n).copied()
}

/// Graphemes → phoneme pieces, before nuclei, glides and stress are applied.
fn pieces(chars: &[char], accent: Option<usize>) -> Vec<Piece> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let final_letter = i + 1 == chars.len();

        if c == 'l' && at(chars, i, 1) == Some('l') {
            push(&mut out, "ʎ", 'l', i, false, false, false);
            i += 2;
            continue;
        }
        if c == 'r' && at(chars, i, 1) == Some('r') {
            push(&mut out, "r", 'r', i, false, false, false);
            i += 2;
            continue;
        }
        if c == 'c' && at(chars, i, 1) == Some('h') {
            push(&mut out, "tʃ", 'c', i, false, false, false);
            i += 2;
            continue;
        }
        // The u in que/qui and gue/gui is silent; gü keeps its u.
        if c == 'q' && at(chars, i, 1) == Some('u') && matches!(at(chars, i, 2), Some('e' | 'i')) {
            push(&mut out, "k", 'q', i, false, false, false);
            i += 2;
            continue;
        }
        if c == 'g' && at(chars, i, 1) == Some('u') && matches!(at(chars, i, 2), Some('e' | 'i')) {
            let sound = g_sound(&out);
            push(&mut out, sound, 'g', i, false, false, false);
            i += 2;
            continue;
        }
        if c == 'g' && at(chars, i, 1) == Some('ü') {
            let sound = g_sound(&out);
            push(&mut out, sound, 'g', i, false, false, false);
            i += 1;
            continue;
        }

        if is_vowel(c) {
            let text = if c == 'ü' { 'u' } else { c };
            push(
                &mut out,
                &text.to_string(),
                c,
                i,
                true,
                accent == Some(i),
                false,
            );
            i += 1;
            continue;
        }

        match c {
            'c' => {
                let s = if matches!(at(chars, i, 1), Some('e' | 'i')) {
                    "θ"
                } else {
                    "k"
                };
                push(&mut out, s, c, i, false, false, false);
            }
            'z' => push(&mut out, "θ", c, i, false, false, false),
            'h' => {}
            'j' => push(&mut out, "x", c, i, false, false, false),
            'ñ' => push(&mut out, "ɲ", c, i, false, false, false),
            'b' | 'v' => {
                let s = b_sound(&out);
                push(&mut out, s, c, i, false, false, false);
            }
            'd' => {
                let s = d_sound(&out, final_letter);
                push(&mut out, s, c, i, false, false, false);
            }
            'r' => {
                let s = r_sound(&out);
                push(&mut out, s, c, i, false, false, false);
            }
            'n' if matches!(at(chars, i, 1), Some('g' | 'k')) => {
                push(&mut out, "ŋ", c, i, false, false, false);
            }
            'g' => {
                let s = if matches!(at(chars, i, 1), Some('e' | 'i')) {
                    "x"
                } else {
                    g_sound(&out)
                };
                push(&mut out, s, c, i, false, false, false);
            }
            'x' => push(&mut out, "ks", c, i, false, false, false),
            'w' => push(&mut out, "w", c, i, false, false, false),
            'y' => {
                let prev_vowel = i > 0 && is_vowel(chars[i - 1]);
                if final_letter && prev_vowel {
                    let glide = if matches!(chars[i - 1], 'u' | 'ü') {
                        "j"
                    } else {
                        "ɪ"
                    };
                    push(&mut out, glide, 'y', i, true, false, true);
                } else if at(chars, i, 1).is_some_and(is_vowel) {
                    push(&mut out, "ʝ", 'y', i, false, false, false);
                } else {
                    push(&mut out, "i", 'y', i, true, false, false);
                }
            }
            _ => push(&mut out, &c.to_string(), c, i, false, false, false),
        }
        i += 1;
    }
    out
}

fn word_ipa(word: &str) -> String {
    let (chars, accent) = decompose(word);
    let mut out = pieces(&chars, accent);
    if out.is_empty() {
        return String::new();
    }

    // Vowel groups are syllables. Two strong vowels split (hiatus); an accented
    // weak vowel and every ü also split; a final-y glide joins the last one.
    let mut nuclei: Vec<Vec<usize>> = Vec::new();
    for (idx, piece) in out.iter().enumerate() {
        if !piece.vowel {
            continue;
        }
        if piece.glide {
            if let Some(nucleus) = nuclei.last_mut() {
                nucleus.push(idx);
            }
            continue;
        }
        let split = nuclei.last().is_none_or(|n| {
            let prev = &out[*n.last().unwrap()];
            piece.src != prev.src + 1
                || piece.letter == 'ü'
                || prev.letter == 'ü'
                || (piece.accented && is_weak(piece.letter))
                || prev.accented
                || (is_strong(piece.letter) && is_strong(prev.letter))
        });
        if split {
            nuclei.push(vec![idx]);
        } else {
            nuclei.last_mut().unwrap().push(idx);
        }
    }
    if nuclei.is_empty() {
        return out.iter().map(|p| p.text.as_str()).collect();
    }

    // Written accent wins. Otherwise: penultimate for vowel/n/s endings, final
    // for the rest. The stress mark goes before the stressed vowel itself.
    let target_nucleus = match accent {
        Some(src) => nuclei
            .iter()
            .position(|n| n.iter().any(|&idx| out[idx].src == src))
            .unwrap_or(nuclei.len() - 1),
        None => {
            let penultimate = matches!(chars.last(), Some('a' | 'e' | 'i' | 'o' | 'u' | 'n' | 's'));
            if penultimate {
                nuclei.len().saturating_sub(2)
            } else {
                nuclei.len() - 1
            }
        }
    };
    let nucleus = &nuclei[target_nucleus];
    let target_piece = match accent {
        Some(src) => nucleus
            .iter()
            .find(|&&idx| out[idx].src == src)
            .copied()
            .unwrap_or(nucleus[0]),
        None if nucleus.len() >= 2
            && is_weak(out[nucleus[0]].letter)
            && is_strong(out[nucleus[1]].letter)
            && !out[nucleus[1]].glide =>
        {
            nucleus[1]
        }
        None => nucleus[0],
    };

    // Unstressed weak vowels in a diphthong become glides. A final-y glide is
    // already set and must not be overwritten.
    for nucleus in &nuclei {
        if nucleus.len() < 2 {
            continue;
        }
        let (first, second) = (nucleus[0], nucleus[1]);
        if out[second].glide {
            continue;
        }
        if is_weak(out[first].letter) {
            out[first].text = if out[first].letter == 'i' {
                "j".to_owned()
            } else {
                "w".to_owned()
            };
        } else if is_strong(out[first].letter) && is_weak(out[second].letter) {
            out[second].text = if out[second].letter == 'i' {
                "ɪ".to_owned()
            } else {
                "ʊ".to_owned()
            };
        }
    }

    let mut result = String::new();
    for (idx, piece) in out.iter().enumerate() {
        if idx == target_piece {
            result.push('ˈ');
        }
        result.push_str(&piece.text);
    }
    result
}

/// Phonemize Spanish text, preserving word spacing and sentence punctuation.
pub fn phonemize(text: &str) -> String {
    let mut result = String::new();
    let mut word = String::new();
    for c in text.chars() {
        if c.is_alphabetic() {
            word.extend(c.to_lowercase());
            continue;
        }
        if !word.is_empty() {
            if !result.is_empty() && !result.ends_with(' ') {
                result.push(' ');
            }
            result.push_str(&word_ipa(&word));
            word.clear();
        }
        if c.is_whitespace() {
            if !result.is_empty() && !result.ends_with(' ') {
                result.push(' ');
            }
        } else if matches!(c, '.' | ',' | '!' | '?') && !result.is_empty() {
            result.push(c);
        }
    }
    if !word.is_empty() {
        if !result.is_empty() && !result.ends_with(' ') {
            result.push(' ');
        }
        result.push_str(&word_ipa(&word));
    }
    result.trim_end().to_owned()
}
