//! The texts that the G2P gets in aula. Each line of stdin is `["<language>", "<text>"]`, with `en`, `pt` or `es`. Each line
//! of stdout is the list of the texts that the model reads for it, in order: the numbers and the symbols are words, each mark has
//! one form, and each sentence is one text. All the rules are in aula (`aula_voice_g2p::neural::inputs`).

use std::io::{Read, Write};
use std::thread;

use aula_voice_g2p::{neural::inputs, spoken::Language};

const THREADS: usize = 6;

fn front(line: &str) -> String {
    let (language, text): (String, String) = serde_json::from_str(line).expect("a line is [language, text]");
    let language = match language.as_str() {
        "en" => Language::English,
        "pt" => Language::Portuguese,
        "es" => Language::Spanish,
        _ => panic!("no language {language:?}: use en, pt or es"),
    };
    serde_json::to_string(&inputs(&text, language)).expect("a list of texts") + "\n"
}

fn main() {
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text).expect("stdin is UTF-8");
    let lines: Vec<&str> = text.lines().collect();
    let size = lines.len().div_ceil(THREADS).max(1);
    let mut out = std::io::stdout().lock();
    thread::scope(|scope| {
        let parts: Vec<_> =
            lines.chunks(size).map(|part| scope.spawn(|| part.iter().map(|l| front(l)).collect::<String>())).collect();
        for part in parts {
            out.write_all(part.join().expect("a thread that ends").as_bytes()).expect("stdout is open");
        }
    });
}
