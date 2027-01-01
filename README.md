# Lilionos LLM

A ~126M-parameter decoder-only language model, being built from scratch.

**Status:** in progress. The data pipeline and BPE tokenizer are being tested. Model training has not started yet.

## Plan

- Byte-level BPE tokenizer with a 32,768 vocabulary, written in Rust
- Data: FineWeb-Edu, about 2.5B tokens
- Model and training: Python and PyTorch
- Hardware: Kaggle, 2x T4 GPUs

## Data pipeline

- `prep_data.py` streams documents into JSONL files
- `data-rs/` trains the tokenizer and writes token shards
- `kaggle_data.ipynb` runs the pipeline on Kaggle

## Run the tests

    cargo test --manifest-path data-rs/Cargo.toml
