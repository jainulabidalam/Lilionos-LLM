use data_rs::Tokenizer;
use serde::Deserialize;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct DocLine {
    text: String,
}

fn collect_jsonl_files(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_file() && path.extension().and_then(|s| s.to_str()) == Some("jsonl") {
            files.push(path);
        }
    }
    files.sort();
    Ok(files)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 5 {
        eprintln!(
            "Usage: {} <raw_dir> <out_tok.json> <vocab_size> <max_mb_of_text>",
            args[0]
        );
        std::process::exit(1);
    }

    let raw_dir = PathBuf::from(&args[1]);
    let out_tok = PathBuf::from(&args[2]);
    let vocab_size: usize = args[3].parse()?;
    let max_mb: usize = args[4].parse()?;
    let max_bytes = max_mb * 1024 * 1024;

    let files = collect_jsonl_files(&raw_dir)?;
    if files.is_empty() {
        return Err(format!("No .jsonl files found in {}", raw_dir.display()).into());
    }

    let mut texts = Vec::new();
    let mut total_bytes = 0usize;

    'outer: for path in &files {
        eprintln!("Reading {}...", path.display());
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let doc: DocLine = serde_json::from_str(&line)?;
            total_bytes += doc.text.len();
            texts.push(doc.text);
            if total_bytes >= max_bytes {
                break 'outer;
            }
        }
    }

    eprintln!(
        "Loaded {} docs ({:.2} MB). Training BPE to vocab_size={}...",
        texts.len(),
        total_bytes as f64 / (1024.0 * 1024.0),
        vocab_size
    );

    let tok = Tokenizer::train(&texts, vocab_size);
    tok.save(&out_tok)?;
    eprintln!(
        "Saved tokenizer (vocab_size={}) to {}",
        tok.vocab_size,
        out_tok.display()
    );
    Ok(())
}
