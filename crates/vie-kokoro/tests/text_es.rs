//! Spanish G2P, pinned against espeak-ng 1.52 (`espeak -q --ipa -v es`) output.
//! espeak is a development-time oracle only: it is neither linked nor shipped.
//! Secondary stress (`ˌ`) and the `e → ɛ` allophone are not reproduced, so
//! those two marks are stripped from the reference transcriptions below.

use vieneu_kokoro::text::phonemize;

fn check(cases: &[(&str, &str)]) {
    for (word, ipa) in cases {
        let got = phonemize(word, "es").unwrap_or_else(|e| panic!("{word}: {e}"));
        assert_eq!(&got, ipa, "word: {word}");
    }
}

#[test]
fn spanish_basic_words() {
    check(&[
        ("hola", "ˈola"),
        ("España", "espˈaɲa"),
        ("trabajo", "tɾaβˈaxo"),
        ("canción", "kanθjˈon"),
        // espeak voices the phrase-initial d of "días" as ð, but standalone
        // "días" is dˈias; we are word-independent so we use the latter.
        ("buenos días", "bwˈenos dˈias"),
        ("gracias", "ɡɾˈaθjas"),
        ("mañana", "maɲˈana"),
        ("llave", "ʎˈaβe"),
        ("gato", "ɡˈato"),
        ("ciudad", "θjuðˈad"),
        ("guitarra", "ɡitˈara"),
        ("perro", "pˈero"),
        ("pero", "pˈeɾo"),
        ("queso", "kˈeso"),
        ("hijo", "ˈixo"),
        ("noche", "nˈotʃe"),
        ("zapato", "θapˈato"),
        ("verde", "bˈeɾðe"),
        ("abogado", "aβoɣˈaðo"),
        ("caballo", "kaβˈaʎo"),
        ("yate", "ʝˈate"),
        ("rey", "rˈeɪ"),
        ("agua", "ˈaɣwa"),
        ("fuego", "fwˈeɣo"),
        ("niño", "nˈiɲo"),
        ("señor", "seɲˈoɾ"),
        ("leche", "lˈetʃe"),
        ("casa", "kˈasa"),
        ("coche", "kˈotʃe"),
        ("mujer", "muxˈeɾ"),
    ]);
}

#[test]
fn spanish_diphthongs_and_stress() {
    check(&[
        ("pingüino", "piŋɡuˈino"),
        ("vergüenza", "beɾɣuˈenθa"),
        ("examen", "eksˈamen"),
        ("taxi", "tˈaksi"),
        ("texto", "tˈeksto"),
        ("wifi", "wˈifi"),
        ("kiwi", "kˈiwi"),
        ("baile", "bˈaɪle"),
        ("aire", "ˈaɪɾe"),
        ("causa", "kˈaʊsa"),
        ("Europa", "eʊɾˈopa"),
        ("familia", "famˈilja"),
        ("historia", "istˈoɾja"),
        ("tiene", "tjˈene"),
        ("quiero", "kjˈeɾo"),
        ("tierra", "tjˈera"),
        ("fuerte", "fwˈeɾte"),
        ("puerta", "pwˈeɾta"),
        ("muy", "mˈuj"),
        ("hay", "ˈaɪ"),
        ("buey", "bwˈeɪ"),
        ("soy", "sˈoɪ"),
        ("estoy", "estˈoɪ"),
        ("seis", "sˈeɪs"),
        ("cuatro", "kwˈatɾo"),
        ("leer", "leˈeɾ"),
        ("creer", "kɾeˈeɾ"),
        ("poeta", "poˈeta"),
        ("toalla", "toˈaʎa"),
        ("hielo", "jˈelo"),
        ("reyes", "rˈeʝes"),
        ("joven", "xˈoβen"),
        ("trabajar", "tɾaβaxˈaɾ"),
        ("teléfono", "telˈefono"),
        ("música", "mˈusika"),
        ("público", "pˈuβliko"),
        ("rápido", "rˈapiðo"),
        ("está", "estˈa"),
        ("estas", "ˈestas"),
        ("estás", "estˈas"),
        ("sí", "sˈi"),
        ("si", "sˈi"),
        ("él", "ˈel"),
        ("el", "ˈel"),
        ("más", "mˈas"),
        ("mas", "mˈas"),
        ("tú", "tˈu"),
        ("tu", "tˈu"),
        ("dé", "dˈe"),
        ("de", "dˈe"),
        ("días", "dˈias"),
    ]);
}

#[test]
fn spanish_allophones_and_final_consonants() {
    check(&[
        ("usted", "ustˈed"),
        ("verdad", "beɾðˈad"),
        ("Madrid", "maðɾˈid"),
        ("pared", "paɾˈed"),
        ("cielo", "θjˈelo"),
        ("fiesta", "fjˈesta"),
        ("tiempo", "tjˈempo"),
        ("puerto", "pwˈeɾto"),
        ("cuerpo", "kwˈeɾpo"),
        ("nuevo", "nwˈeβo"),
        ("bueno", "bwˈeno"),
        ("puedo", "pwˈeðo"),
        ("tengo", "tˈeŋɡo"),
        ("vengo", "bˈeŋɡo"),
        ("lengua", "lˈeŋɡwa"),
        ("cinco", "θˈinko"),
        ("blanco", "blˈanko"),
        ("campo", "kˈampo"),
        ("banco", "bˈanko"),
        ("antes", "ˈantes"),
        ("grande", "ɡɾˈande"),
        ("mundo", "mˈundo"),
        ("juntos", "xˈuntos"),
        ("hombres", "ˈombɾes"),
        ("mujeres", "muxˈeɾes"),
        ("sol", "sˈol"),
        ("flor", "flˈoɾ"),
        ("amor", "amˈoɾ"),
        ("doctor", "doktˈoɾ"),
        ("color", "kolˈoɾ"),
        ("señora", "seɲˈoɾa"),
        ("por", "pˈoɾ"),
        ("para", "pˈaɾa"),
        ("porque", "pˈoɾke"),
        ("cuando", "kwˈando"),
        ("donde", "dˈonde"),
        ("como", "kˈomo"),
        ("todo", "tˈoðo"),
        ("otro", "ˈotɾo"),
        ("nosotros", "nosˈotɾos"),
        ("vosotros", "bosˈotɾos"),
        ("ustedes", "ustˈeðes"),
    ]);
}

#[test]
fn spanish_g2p_emits_only_vocab_phonemes() {
    let vocab = vieneu_kokoro::assets::load_vocab();
    let text = "Buenos días, señor. ¿Cómo está usted? Gracias por todo.";
    let ipa = phonemize(text, "es").unwrap();
    assert!(ipa.chars().any(|c| !c.is_whitespace()));
    assert!(
        ipa.chars().all(|c| vocab.contains_key(&c)),
        "out-of-vocab phonemes in {ipa:?}"
    );
}
