use vieneu_supertonic::engine::{encode, sample_noise};

#[test]
fn encode_maps_codepoints_through_indexer_and_drops_unknown() {
    let mut indexer = vec![-1i64; 128];
    indexer['H' as usize] = 1;
    indexer['i' as usize] = 2;
    let (ids, mask) = encode(&indexer, "Hi!", "en");
    assert_eq!(ids, vec![1, 2]);
    assert_eq!(mask, vec![1.0, 1.0]);
}

#[test]
fn encode_empty_text_is_empty() {
    let indexer = vec![-1i64; 128];
    let (ids, mask) = encode(&indexer, "", "en");
    assert!(ids.is_empty());
    assert!(mask.is_empty());
}

#[test]
fn sample_noise_is_seeded_and_masked() {
    let mask = vec![1.0; 6];
    let a = sample_noise(42, 1, 2, 3, &mask);
    let b = sample_noise(42, 1, 2, 3, &mask);
    let c = sample_noise(43, 1, 2, 3, &mask);
    assert_eq!(a, b);
    assert_ne!(a, c);
    assert!(a.iter().all(|v| v.is_finite()));
    let zero_masked = sample_noise(42, 1, 2, 3, &[0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    assert_eq!(zero_masked[0], 0.0);
    assert_eq!(zero_masked[2], 0.0);
    assert_eq!(sample_noise(42, 1, 4, 3, &vec![1.0; 12]).len(), 12);
}

#[test]
fn sample_noise_is_standard_normal() {
    let len = 20_000;
    let mask = vec![1.0; len];
    let v = sample_noise(42, 1, 1, len, &mask);
    let mean = v.iter().sum::<f32>() / len as f32;
    let var = v.iter().map(|x| x * x).sum::<f32>() / len as f32;
    assert!(mean.abs() < 0.05, "noise mean {mean} should be ~0");
    assert!((var - 1.0).abs() < 0.05, "noise variance {var} should be ~1");
}
