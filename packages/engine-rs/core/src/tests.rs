//! Tests of the whole engine with random weights (no model files, so they run in CI). The random
//! weight files and the inputs are those of packages/engine-tests (src/fixtures.ts and
//! test/adversarial.test.ts), so the golden hashes here are the hashes of the WebAssembly build
//! there: the native build and the WebAssembly build give the same bytes.

use crate::weights::tensor_list;
use crate::{Engine, Kind, Options};

const IDS: [u32; 9] = [1, 20, 31, 44, 52, 60, 3, 18, 2];
const STRESS: [u8; 9] = [0, 1, 2, 0, 1, 2, 0, 1, 2];

/// The hashes of src/engines.ts (the optimized build).
const GOLDEN: [(Kind, &str, &str); 2] = [
    (
        Kind::TinyVoca,
        "d48f88fde4d1b683144c84006a932c3ef82498c198168e3aa9d47d5fa98d1125",
        "e8b2fe8d6d06b24b45439ee1ed5e83a52f7f7475be4920d34ec1498f30683795",
    ),
    (
        Kind::Student,
        "36adfec4f5d3dc52f8356928c2d2aa60d5043f79a92c86199853dfd0ba8684ed",
        "c75813e325606cad69e2fefebe4f8e37d72e0a4a53e971213b71c23f53fd89d7",
    ),
];

/// `randomWeights` of src/fixtures.ts: the same bytes for the tensors (the header may differ).
fn random_weights(kind: Kind, edit: impl Fn(&mut String, &mut Vec<usize>)) -> Vec<u8> {
    let (vocab, voices) = (if kind == Kind::TinyVoca { 76 } else { 178 }, 2);
    let mut s: u32 = if kind == Kind::TinyVoca { 1 } else { 2 };
    let mut next = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        s as f64 / 4_294_967_296.0 - 0.5
    };
    let tensors = tensor_list(kind, vocab, voices, 8);
    let mut declared = tensors.clone();
    for (name, shape) in &mut declared {
        edit(name, shape);
    }
    let list: Vec<String> =
        declared.iter().map(|(n, s)| format!("[\"{n}\",{s:?}]").replace(' ', "")).collect();
    let blocks = if kind == Kind::Student { ",\"head_blocks\":8" } else { "" };
    let header = format!(
        "{{\"kind\":\"{}\",\"dtype\":\"f32\",\"config\":{{\"vocab\":{vocab},\"voices\":{voices},\"channels\":192{blocks}}},\"tensors\":[{}]}}",
        kind.name(),
        list.join(",")
    );
    let mut file = b"AVW1".to_vec();
    file.extend((header.len() as u32).to_le_bytes());
    file.extend(header.as_bytes());
    file.resize(file.len().div_ceil(16) * 16, 0);
    for (name, shape) in &tensors {
        let size: usize = shape.iter().product();
        let norm =
            ["norm.weight", "norm1.weight", "norm2.weight", "norm_in.weight", "norm_out.weight"]
                .iter()
                .any(|n| name.ends_with(n));
        for j in 0..size {
            let v = if name.ends_with("_tokens") {
                (j % 2) as f32
            } else if norm {
                1.0
            } else {
                (0.2 * next()) as f32
            };
            // The duration bias of `engine(kind)`: about 4 frames a token.
            let v = if name == "model.duration.out.bias" { 5f64.ln() as f32 } else { v };
            file.extend(v.to_le_bytes());
        }
        file.resize(file.len().div_ceil(16) * 16, 0);
    }
    file
}

fn engine(kind: Kind) -> Engine {
    let mut e = Engine::new(&random_weights(kind, |_, _| {})).unwrap();
    e.set_parity(false);
    e
}

fn options(kind: Kind) -> Options<'static> {
    Options { stress: (kind == Kind::TinyVoca).then_some(&STRESS[..]), ..Options::default() }
}

/// SHA-256 (FIPS 180-4) of the little-endian bytes of 32-bit values.
fn sha256(values: impl IntoIterator<Item = u32>) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut data: Vec<u8> = values.into_iter().flat_map(u32::to_le_bytes).collect();
    let bits = (data.len() as u64) * 8;
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend(bits.to_be_bytes());
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    for chunk in data.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[4 * i..4 * i + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            v = [
                t1.wrapping_add(s0).wrapping_add(maj),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

#[test]
fn sha256_of_abc() {
    // "abc" is not whole 32-bit values; check the empty input and one value instead.
    assert_eq!(sha256([]), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    // SHA-256 of the bytes 00 00 00 00.
    assert_eq!(sha256([0]), "df3f619804a92fdb4057192dc43dd748ea778adc52bc498ce80524c014b81119");
}

#[test]
fn golden_hashes() {
    for (kind, durations, audio) in GOLDEN {
        let mut e = engine(kind);
        let out = e.speak(&IDS, &Options { seed: 3, ..options(kind) }).unwrap();
        assert_eq!(sha256(out.durations.iter().copied()), durations, "{} durations", kind.name());
        assert_eq!(sha256(out.audio.iter().map(|x| x.to_bits())), audio, "{} audio", kind.name());
    }
}

#[test]
fn optimized_against_parity() {
    for kind in [Kind::TinyVoca, Kind::Student] {
        let mut e = engine(kind);
        let a = e.speak(&IDS, &options(kind)).unwrap();
        e.set_parity(true);
        let b = e.speak(&IDS, &options(kind)).unwrap();
        assert_eq!(a.durations, b.durations, "{}", kind.name());
        let (mut error, mut signal, mut max) = (0.0f64, 0.0f64, 0.0f32);
        for (x, y) in a.audio.iter().zip(&b.audio) {
            error += ((x - y) as f64).powi(2);
            signal += (*y as f64).powi(2);
            max = max.max((x - y).abs());
        }
        let snr = 10.0 * (signal / error.max(1e-300)).log10();
        assert!(snr >= 100.0 && max <= 1e-5, "{}: SNR {snr:.1} dB, max {max:e}", kind.name());
    }
}

#[test]
fn the_same_bytes_on_reuse() {
    for kind in [Kind::TinyVoca, Kind::Student] {
        let mut e = engine(kind);
        let short = e.speak(&IDS, &options(kind)).unwrap();
        let long: Vec<u32> = (0..160).map(|i| 1 + (i * 7) % 60).collect();
        let stress: Vec<u8> = (0..160).map(|i| (i % 3) as u8).collect();
        let long_options = Options {
            stress: (kind == Kind::TinyVoca).then_some(&stress[..]),
            ..Options::default()
        };
        e.speak(&long, &long_options).unwrap();
        let again = e.speak(&IDS, &options(kind)).unwrap();
        assert_eq!(again.durations, short.durations);
        assert!(again.audio.iter().zip(&short.audio).all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(e.durations(&IDS, &options(kind)).unwrap(), short.durations);
    }
}

/// The input faults of #24 that the types of Rust allow (whole numbers are already whole).
#[test]
fn bad_inputs_give_errors() {
    let mut t = engine(Kind::TinyVoca);
    let mut s = engine(Kind::Student);
    let fails = |e: &mut Engine, ids: &[u32], o: Options, what: &str| {
        let error = e.speak(ids, &o).err().unwrap_or_else(|| panic!("no error for {what}"));
        assert!(!error.to_string().is_empty());
    };
    fails(
        &mut t,
        &IDS,
        Options { stress: Some(&STRESS[..3]), ..Options::default() },
        "short stress",
    );
    fails(&mut t, &IDS, Options::default(), "no stress");
    fails(&mut s, &[], Options::default(), "no tokens");
    fails(&mut s, &[178], Options::default(), "a token out of range");
    fails(&mut s, &IDS, Options { voice: Some(2), ..Options::default() }, "a voice out of range");
    let huge = [u32::MAX; 9];
    fails(&mut s, &IDS, Options { durations: Some(&huge), ..Options::default() }, "huge durations");
    fails(
        &mut s,
        &IDS,
        Options { durations: Some(&[1; 3]), ..Options::default() },
        "short durations",
    );
    fails(&mut s, &IDS, Options { pitch_shift: f32::NAN, ..Options::default() }, "NaN pitch shift");
    fails(
        &mut s,
        &IDS,
        Options { pitch_range: f32::INFINITY, ..Options::default() },
        "infinite range",
    );
    fails(&mut s, &IDS, Options { speed: f32::NAN, ..Options::default() }, "NaN speed");
    fails(&mut s, &IDS, Options { durations: Some(&[0; 9]), ..Options::default() }, "no frames");
    // A token that is not a phone (the random weights mark the odd ids as phones): one duration, whose
    // size its presence logit decides.
    let one = [0u8];
    assert_eq!(
        t.durations(&[14], &Options { stress: Some(&one), ..Options::default() }).unwrap().len(),
        1
    );
}

#[test]
fn bad_weight_files_give_errors() {
    for kind in [Kind::TinyVoca, Kind::Student] {
        let good = random_weights(kind, |_, _| {});
        for cut in [0, 3, 7, 20, 200, good.len() / 2, good.len() - 1] {
            let error = Engine::new(&good[..cut]).err().expect("a truncated file");
            assert!(!error.to_string().is_empty());
        }
        let mut longer = good.clone();
        longer.extend([0; 16]);
        assert!(Engine::new(&longer).is_err(), "bytes after the tensors");
        // A header whose shapes do not match the model.
        let lies = random_weights(kind, |name, shape| {
            if name.ends_with("attention.qkv.weight") {
                shape[1] = 192;
            }
        });
        assert!(Engine::new(&lies).is_err(), "a qkv shape that does not match");
        let renamed = random_weights(kind, |name, _| {
            if name == "model.tokens.weight" {
                *name = "model.token.weight".into();
            }
        });
        assert!(Engine::new(&renamed).is_err(), "a renamed tensor");
        // A NaN weight.
        let mut nan = good.clone();
        let header = u32::from_le_bytes(nan[4..8].try_into().unwrap()) as usize;
        let at = (8 + header).div_ceil(16) * 16;
        nan[at..at + 4].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(Engine::new(&nan).is_err(), "a NaN weight");
    }
}
