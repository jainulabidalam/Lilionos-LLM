use data_rs::Tokenizer;
use serde::Deserialize;
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

const VAL_SHARD_TOKENS: usize = 10_000_000;
const TRAIN_SHARD_TOKENS: usize = 100_000_000;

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

fn open_shard(out_dir: &Path, shard_idx: usize) -> std::io::Result<(BufWriter<File>, usize, PathBuf)> {
    let (name, limit) = if shard_idx == 0 {
        ("shard_val_0000.bin".to_string(), VAL_SHARD_TOKENS)
    } else {
        (format!("shard_train_{:04}.bin", shard_idx), TRAIN_SHARD_TOKENS)
    };
    let path = out_dir.join(name);
    let writer = BufWriter::new(File::create(&path)?);
    Ok((writer, limit, path))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 4 {
        eprintln!("Usage: {} <raw_dir> <out_dir> <tok.json>", args[0]);
        std::process::exit(1);
    }

    let raw_dir = PathBuf::from(&args[1]);
    let out_dir = PathBuf::from(&args[2]);
    let tok_path = PathBuf::from(&args[3]);

    fs::create_dir_all(&out_dir)?;
    let tok = Tokenizer::load(&tok_path)?;
    let eot = tok.eot_id();

    let files = collect_jsonl_files(&raw_dir)?;
    if files.is_empty() {
        return Err(format!("No .jsonl files found in {}", raw_dir.display()).into());
    }

    let mut shard_idx = 0usize;
    let (mut writer, mut shard_limit, mut shard_path) = open_shard(&out_dir, shard_idx)?;
    let mut tokens_in_shard = 0usize;

    let mut total_docs = 0usize;
    let mut total_tokens = 0usize;
    let mut total_bytes = 0usize;

    for path in &files {
        eprintln!("Sharding {}...", path.display());
        let file = File::open(path)?;
        let reader = BufReader::new(file);

        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let doc: DocLine = serde_json::from_str(&line)?;
            total_bytes += doc.text.len();

            let mut ids = tok.encode(&doc.text);
            ids.push(eot);

            for id in ids {
                let id_u16 = u16::try_from(id)
                    .map_err(|_| format!("Token id {id} exceeds u16::MAX"))?;
                writer.write_all(&id_u16.to_le_bytes())?;
                tokens_in_shard += 1;
                total_tokens += 1;

                if tokens_in_shard >= shard_limit {
                    writer.flush()?;
                    eprintln!(
                        "Wrote {} ({} tokens)",
                        shard_path.display(),
                        tokens_in_shard
                    );
                    shard_idx += 1;
                    (writer, shard_limit, shard_path) = open_shard(&out_dir, shard_idx)?;
                    tokens_in_shard = 0;
                }
            }

            total_docs += 1;
            if total_docs % 5_000 == 0 {
                eprintln!("Processed {total_docs} docs ({total_tokens} tokens)...");
            }
        }
    }

    writer.flush()?;
    eprintln!(
        "Wrote {} ({} tokens)",
        shard_path.display(),
        tokens_in_shard
    );

    let bytes_per_token = if total_tokens > 0 {
        total_bytes as f64 / total_tokens as f64
    } else {
        0.0
    };
    println!(
        "docs={}, tokens={}, bytes/token={:.4}",
        total_docs, total_tokens, bytes_per_token
    );
    Ok(())
}
