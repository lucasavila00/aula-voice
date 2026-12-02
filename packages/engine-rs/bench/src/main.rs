//! The native speed check of the engine (one thread). It reads a weight file and a cue file, runs
//! every call, and prints x real time: the best of N runs of all calls. The calls are those of the
//! browser check (bench/engine.html): tiny-voca with voice 1, the student with Kokoro's durations
//! (`student_durations`). scripts/ort-native.py times ONNX Runtime CPU on the same calls. With
//! `--out`, it writes each call's durations and audio as JSON lines.
//!
//! ```text
//! aula-voice-bench <weights.avw> <cues.json> [--repeats N] [--out calls.jsonl]
//! ```
//!
//! The cue files: results/tiny-voca.json (`sentences` of `ids` and `stress`) and results/kokoro.json
//! (`input_ids`). This wrapper holds no model logic.

use aula_voice_engine::{Engine, Options};
use std::io::Write;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!(
            "usage: aula-voice-bench <weights.avw> <cues.json> [--repeats N] [--out calls.jsonl]"
        );
        std::process::exit(2);
    }
    let flag =
        |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
    let repeats: usize = flag("--repeats").map_or(3, |r| r.parse().expect("--repeats N"));
    let weights = std::fs::read(&args[1]).expect("the weight file");
    let cues: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&args[2]).expect("the cue file")).expect("JSON cues");
    let numbers = |v: &serde_json::Value| -> Vec<u32> {
        v.as_array()
            .expect("an array")
            .iter()
            .map(|x| x.as_u64().expect("a whole number") as u32)
            .collect()
    };
    // (ids, stress, durations)
    type Call = (Vec<u32>, Option<Vec<u8>>, Option<Vec<u32>>);
    let mut calls: Vec<Call> = Vec::new();
    for cue in cues.as_array().expect("a list of cues") {
        if let Some(sentences) = cue.get("sentences").and_then(|s| s.as_array()) {
            for s in sentences {
                let stress = numbers(&s["stress"]).into_iter().map(|x| x as u8).collect();
                calls.push((numbers(&s["ids"]), Some(stress), None));
            }
        } else {
            let durations = cue.get("student_durations").map(numbers);
            calls.push((numbers(&cue["input_ids"]), None, durations));
        }
    }

    let start = Instant::now();
    let mut engine = Engine::new(&weights).unwrap_or_else(|e| panic!("{e}"));
    let load = start.elapsed().as_secs_f64();
    let run = |engine: &mut Engine, out: Option<&mut dyn Write>| -> usize {
        let mut samples = 0;
        let mut out = out;
        for (ids, stress, durations) in &calls {
            let options = Options {
                stress: stress.as_deref(),
                voice: Some(if stress.is_some() { 1 } else { 0 }),
                durations: durations.as_deref(),
                ..Options::default()
            };
            let speech = engine.speak(ids, &options).unwrap_or_else(|e| panic!("{e}"));
            samples += speech.audio.len();
            if let Some(w) = out.as_deref_mut() {
                let line =
                    serde_json::json!({ "durations": speech.durations, "audio": speech.audio });
                writeln!(w, "{line}").expect("write");
            }
        }
        samples
    };
    // Warm up (the work space grows to the longest call), and write the outputs.
    match flag("--out") {
        Some(path) => {
            let mut file =
                std::io::BufWriter::new(std::fs::File::create(path).expect("the output file"));
            run(&mut engine, Some(&mut file));
        }
        None => {
            run(&mut engine, None);
        }
    }
    let mut best = f64::INFINITY;
    let mut samples = 0;
    for _ in 0..repeats {
        let start = Instant::now();
        samples = run(&mut engine, None);
        best = best.min(start.elapsed().as_secs_f64());
    }
    let seconds = samples as f64 / aula_voice_engine::SAMPLE_RATE as f64;
    println!(
        "{} ({}): {} calls, {seconds:.1} s of audio in {best:.3} s: {:.1}x real time (load {load:.3} s)",
        engine.kind().name(),
        if engine.parity() { "parity" } else { "optimized" },
        calls.len(),
        seconds / best
    );
}
