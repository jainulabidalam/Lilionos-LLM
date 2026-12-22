# Lilionos LLM: Project Brief

A from-scratch small language model, trained on Kaggle 2x T4, Python for the model and Rust for the data pipeline.
This document is self-contained. Read all of it before writing code.

---

## 0. Rules for the AI reading this

1. **Decisions in section 4 are frozen.** Do not change the architecture, vocab size, data, or tooling on your own. If you think one is wrong, say so and explain why, then wait for the owner.
2. **"From scratch" means:** no pretrained weights, no `transformers`, no `tokenizers`, no `tiktoken`, no `sentencepiece`, no `peft`/`trl`. Allowed: `torch`, `numpy`, `regex`, `datasets` (only to download data), `pytest`.
3. **Do not claim anything works unless you ran it.** Every task in section 7 has an acceptance test. Report what you ran and the real output.
4. Keep code small and readable. One file per concern. No framework-style abstractions.
5. Dev machine is **Windows + PowerShell** (no `&&`, use `;` or separate lines, backslash paths). Training runs on **Kaggle (Linux)**. Code must run on both; CPU smoke tests must work on Windows.
6. When something is unclear, ask one specific question instead of guessing.

---

## 1. Goal

Train a ~126M-parameter decoder-only language model from random initialization, end to end, with our own tokenizer, model code and training loop. Then fine-tune it (SFT) so it answers in a chat format.

Honest expectation: it will write fluent but unreliable text and be a weak chatbot. The value is that every piece is ours and understood.

## 2. Hard constraints

- Hardware: Kaggle notebook, GPU = **T4 x2** (16 GB each, no NVLink). T4 has **no bf16** and **no FlashAttention-2**.
- Kaggle limits: ~30 GPU-hours/week, one session max ~12 h, ~20 GB working disk.
- Model size: under 200M parameters. Chosen: ~126M.
- Languages: **Python** (training, model, SFT) and **Rust** (tokenizer training, tokenization, sharding; later maybe inference).

## 3. Environment

| Thing | Value |
|---|---|
| Project folder | `F:\Lilionos-LLM` |
| Dev OS / shell | Windows, PowerShell, VS Code |
| Training | Kaggle notebook, Linux, 2x T4, `torchrun` |
| Rust | stable toolchain; needs Visual Studio C++ Build Tools on Windows |
| Python | 3.10+ ; torch 2.x ; numpy ; regex ; datasets ; pytest |

## 4. Frozen decisions

| Item | Decision | Why |
|---|---|---|
| Size | ~125.9M params | Fits 2x T4 in hours/days, not years. 4B would need ~64 GB optimizer memory and years of compute. |
| Architecture | Qwen3-style decoder: RMSNorm, RoPE, GQA, QK-norm, SwiGLU, no biases, tied embeddings | Modern recipe at small size |
| Layers / width | 16 layers, d_model 768 | Deeper-thinner works better than 12x768 at this size |
| Heads | 12 query heads, 4 KV heads, head_dim 64 | GQA |
| FFN | SwiGLU, hidden 2048 | about 8/3 x d_model |
| Context | 1024 | Memory/time on T4 |
| Vocab | 32,768 byte-level BPE, our own | Saves ~14M embedding params vs GPT-2's 50k |
| Data | FineWeb-Edu `sample-10BT`, ~2.5B tokens | Clean, educational English web text |
| Precision | fp16 autocast + GradScaler | T4 has no bf16 |
| Parallelism | DDP via `torchrun --nproc_per_node=2` | |
| Chat | SFT after pretraining with ChatML-style special tokens | |

## 5. Repository layout (target)

```
F:\Lilionos-LLM\
  PROJECT_BRIEF.md
  prep_data.py              DONE  streams FineWeb-Edu to raw\*.jsonl
  data-rs\                  DONE  Rust crate (tokenizer + sharder)
    Cargo.toml  Cargo.lock
    src\lib.rs              BPE: pretokenizer, trainer, encoder, decoder
    src\bin\train_bpe.rs    trains tokenizer -> tok.json
    src\bin\shard.rs        tokenizes raw\*.jsonl -> shards\*.bin
  raw\                      generated (jsonl, ~8 GB for full run)
  tok.json                  generated
  shards\                   generated (u16 token files, ~5 GB)
  train\                    TO DO (Python)
    tokenizer.py            Python encode/decode, must match Rust
    model.py                the transformer
    data.py                 memmap batch sampler
    train.py                DDP training loop, checkpoint/resume
    sample.py               text generation
    sft_data.py, sft.py     chat fine-tuning
    tests\                  pytest acceptance tests
  checkpoints\              generated
```

## 6. What already exists (written and tested)

Built and tested in a Linux sandbox (3 unit tests pass; a 4k-vocab tokenizer trained on 23 MB of local text, sharded, and all 1,557 docs decoded back byte-exact including Bengali, Hindi, emoji). **Not yet run on real FineWeb-Edu, with a 32k vocab, or on the owner's Windows machine.**

### 6.1 Tokenizer (`data-rs/src/lib.rs`)

- Byte-level BPE. Ids `0..=255` are raw bytes. Merge `k` creates id `256 + k`. Then 3 special tokens at the end.
- Special tokens, in order, at ids `256 + n_merges + i`:
  `<|endoftext|>`, `<|im_start|>`, `<|im_end|>`.
  With a full 32,768 vocab: `n_merges = 32509`, so **EOT = 32765, IM_START = 32766, IM_END = 32767**.
  Always read the real values from `tok.json` (`vocab_size`; specials are the last 3 ids).
- Pre-tokenizer regex (must be copied exactly into Python with the `regex` module, not `re`):
  ```
  '(?:s|t|re|ve|m|ll|d)| ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+
  ```
  Digits are split one per token. `\p{M}` keeps combining marks (Bengali/Hindi) inside words.
- Encoding one pre-token: start from its UTF-8 bytes as ids; repeatedly find the adjacent pair with the **lowest merge rank**, replace all occurrences left to right with the new id; stop when no pair has a rank.
- Specials are **not** parsed from text. Add them explicitly.
- `tok.json` format:
  ```json
  {"vocab_size": 32768, "merges": [[a,b], ...], "specials": ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]}
  ```
  `merges[k] = [a, b]` means ids `a` and `b` merge into id `256 + k`.

### 6.2 Shards (`shard.rs`)

- Input: `raw\*.jsonl`, one `{"text": "..."}` per line.
- Each doc is tokenized, then `<|endoftext|>` is appended.
- Output: `shards\shard_val_0000.bin` (first **10,000,000** tokens, validation), then `shard_train_0001.bin`, `...` each **100,000,000** tokens, plus a smaller final shard.
- File format: raw **uint16 little-endian**, no header. Read with `np.memmap(path, dtype="<u2", mode="r")` (works because vocab < 65536).
- Docs are concatenated; EOT marks boundaries. Sequences may span docs. That is fine.

### 6.3 Commands (PowerShell, from `F:\Lilionos-LLM`)

```powershell
pip install datasets
python prep_data.py                      # set MAX_DOCS = 20_000 first for a smoke test
cd data-rs
cargo build --release
.\target\release\train_bpe.exe ..\raw ..\tok.json 32768 400    # reads first 400 MB of text
.\target\release\shard.exe ..\raw ..\shards ..\tok.json
```

For the 20k-doc smoke test use vocab `16384`; a tiny corpus cannot support 32k merges (the trainer warns and stops early, which is fine). The final lines of `shard` print `docs, tokens, bytes/token`. On FineWeb-Edu at 32k vocab, roughly 4 bytes/token is expected (not verified).

## 7. Tasks remaining (do in this order)

Every task is done only when its acceptance test passes and you have shown the output.

### T1. `train/tokenizer.py`
- Class `Tokenizer` with `load(path)`, `encode(text) -> list[int]`, `decode(ids) -> str`, attributes `vocab_size`, `eot`, `im_start`, `im_end`.
- Same algorithm and regex as 6.1. Cache pre-token results in a dict for speed.
- **Acceptance:** (a) decode(encode(s)) == s for English, Bengali, Hindi, emoji, newlines, long whitespace runs; (b) for 50 docs from `raw\part_0000.jsonl`, `encode(doc) + [eot]` equals the matching slice of tokens read from the shard (split the shard on `eot`).

### T2. `train/model.py`
Exact spec in section 8. `GPT(config)` with `forward(idx, targets=None) -> (logits, loss)`.
- **Acceptance:** (a) parameter count within 1% of 125.9M for the full config; (b) at init, loss on random tokens is about `ln(32768) = 10.40`; (c) causality test: changing token `t` does not change logits at positions `< t`; (d) tiny config (2 layers, d=64) overfits one fixed batch to loss < 0.1 in about 300 CPU steps.

### T3. `train/data.py`
- Loads all `shard_train_*.bin` via memmap; val from `shard_val_0000.bin`.
- `get_batch(split, micro_batch, seq_len, step, rank, seed)` returns `x, y` (`y` = `x` shifted by 1) as int64 tensors. Sampling = random window start, **deterministic from `(seed, step, rank, micro_index)`** so resume does not need data-loader state. Windows may cross shard boundaries only if you handle it; simplest is to pick a shard first, then a start within it.
- `num_workers=0`; no DataLoader needed.
- **Acceptance:** same args give identical batches; `y[:, :-1] == x[:, 1:]`; different ranks get different batches.

### T4. `train/train.py`
Hyperparameters in section 9. Must:
- run single-process (CPU or one GPU) and under `torchrun --standalone --nproc_per_node=2`;
- use fp16 autocast + `torch.cuda.amp.GradScaler` on GPU (plain fp32 on CPU for tests);
- use `model.no_sync()` on all but the last gradient-accumulation micro-step under DDP;
- log: step, loss, lr, grad norm, tokens/sec, scaler scale; print "NaN/inf loss" and skip the step if it occurs;
- eval every 250 steps on the val shard (fixed 50 micro-batches) and print val loss and bits-per-byte; also print 2 samples from fixed prompts;
- checkpoint every 30 minutes and at the end (`ckpt_latest.pt`: model, optimizer, scaler, step, config, args, tokenizer path). Keep the last 2;
- `--resume PATH`, and `--max_hours H` (save and exit cleanly when exceeded, default 11);
- `--tiny` flag for a CPU smoke config.
- **Acceptance:** (a) `--tiny` runs 50 steps on CPU and loss decreases; (b) kill and resume: the loss on the first resumed step matches an uninterrupted run (to within 1e-3 on CPU); (c) on GPU, report tokens/sec.

### T5. `train/sample.py`
- Load checkpoint, take a prompt, generate with temperature and top-k, KV cache optional (not required). Stop at EOT.
- **Acceptance:** produces text from a tiny checkpoint without errors.

### T6. Kaggle run (the owner does this, you prepare it)
See section 10. Deliver: a notebook cell list and the exact `torchrun` command.

### T7. SFT (`sft_data.py`, `sft.py`), after pretraining works
- Data: a public chat dataset such as SmolTalk or Alpaca-cleaned, downloaded with `datasets` (data only, not models).
- Format (ChatML-style):
  ```
  <|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n{answer}<|im_end|>\n
  ```
  Special tokens are inserted as ids, not encoded from text.
- Loss only on assistant tokens (mask everything else with -100). Generation stops at `<|im_end|>`.
- LR 5e-5 cosine to 0, ~2 epochs, 64 sequences per step (use grad accumulation), max length 1024.
- **Acceptance:** loss mask test (only assistant spans counted); model produces `<|im_end|>` after answering on held-out prompts.

### T8. Later, not now
Rust inference binary; HellaSwag-style eval; a bigger second run (only if run 1 is healthy).

## 8. Exact model spec

```
vocab_size    32768   (read from tok.json; pad to a multiple of 64 if needed)
n_layer       16
d_model       768
n_head        12      (query heads)
n_kv_head     4       (each KV head is shared by 3 query heads)
head_dim      64
ffn_hidden    2048
seq_len       1024
rope_theta    10000
norm_eps      1e-6
tied embeddings (lm_head.weight is tok_emb.weight)
no bias in any Linear
no dropout
```

Block (pre-norm):
```
x = x + attn(rmsnorm(x))
x = x + mlp(rmsnorm(x))
```
Attention:
- `q = Wq x` (768->768), `k = Wk x` and `v = Wv x` (768->256), `o = Wo` (768->768).
- Reshape to heads. Apply **QK-norm**: an RMSNorm (learned weight, size 64) over `head_dim` on `q` and on `k`, **before** RoPE.
- Apply RoPE (rotate-half / Llama style) to `q` and `k`.
- Expand `k`,`v` from 4 to 12 heads with `repeat_interleave(3, dim=1)` (do not rely on `enable_gqa`; it needs newer PyTorch).
- `F.scaled_dot_product_attention(q, k, v, is_causal=True)`. On T4 this uses the memory-efficient kernel, not FlashAttention.

MLP (SwiGLU): `down( silu(gate(x)) * up(x) )`, with `gate`,`up`: 768->2048 and `down`: 2048->768.

RMSNorm: compute in fp32, then cast back, learned weight, no bias.

Init: all Linear and Embedding weights `N(0, 0.02)`; scale `o_proj` and `down_proj` weights by `1/sqrt(2 * n_layer)`; norm weights = 1.

Parameter count check: per layer = 1,572,864 (attn) + 4,718,592 (MLP) + 1,664 (norms) = 6,293,120; x16 = 100,689,920; embeddings 25,165,824; final norm 768. **Total about 125.86M.**

## 9. Training hyperparameters

| Item | Value |
|---|---|
| Global batch | 524,288 tokens/step (512 sequences of 1024) |
| Micro-batch per GPU | 8 sequences (drop to 4 if OOM) |
| Grad accumulation | `524288 / (micro * 1024 * world_size)` = 32 with micro 8 and 2 GPUs |
| Steps | ~4,768 for 2.5B tokens (see decision rule below) |
| Optimizer | AdamW, betas (0.9, 0.95), eps 1e-8 |
| Weight decay | 0.1 on tensors with ndim >= 2 only (no decay on norms) |
| LR | peak 6e-4, linear warmup 200 steps, cosine to 6e-5 |
| Grad clip | 1.0 (unscale before clipping) |
| Precision | fp16 autocast, GradScaler (default init scale 2^16) |
| Seed | 1337 |
| `torch.compile` | off by default; add a flag; try only after correctness is proven |

**Decision rule on length:** measure tokens/sec over steps 20-60 on Kaggle. Rough estimate is 15k-35k tokens/sec for both GPUs together, which means 20-45 wall-clock hours for 2.5B tokens (not verified). If below ~20k tokens/sec, set `max_steps` to ~2,860 (1.5B tokens) and recompute the schedule. The LR schedule must be defined by `max_steps`, so decide before the real run.

## 10. Kaggle workflow and gotchas

1. Upload `shards\` + `tok.json` as a **Kaggle Dataset** (about 5 GB). Upload the `train\` code as a second small dataset (or a private GitHub repo).
2. New notebook: Accelerator **GPU T4 x2**, Internet on.
3. Run training as a **script**, not inside the notebook kernel:
   ```
   !torchrun --standalone --nproc_per_node=2 /kaggle/input/<code>/train/train.py \
       --data /kaggle/input/<shards> --tok /kaggle/input/<shards>/tok.json \
       --out /kaggle/working/ckpt --max_hours 11
   ```
4. Use **Save Version -> Save & Run All (Commit)** so it runs in the background (browser can close). Max ~12 h per session.
5. Checkpoints go to `/kaggle/working`. After each session, save the notebook output as a new **Dataset**, attach it to the next session, and pass `--resume /kaggle/input/<ckpt>/ckpt_latest.pt`. **This step is where runs get lost; test resume on a tiny run first.**
6. Checkpoint size is about 1.5 GB (fp32 weights + AdamW state). Keep only the last 2.
7. T4 gotchas: no bf16 (use fp16 + scaler); watch for NaN loss; keep RMSNorm/softmax in fp32; SDPA falls back to the memory-efficient kernel; NCCL over PCIe is fine because gradients sync only once per 32 micro-steps.
8. `/kaggle/working` has about 20 GB. Do not copy shards there; read them from `/kaggle/input`.

## 11. Expected behavior and how to judge it

- Step 0 loss is about 10.40. It should fall to roughly 7 within the first few hundred steps, then slowly toward ~3.3-3.6 val loss at 2.5B tokens (rough expectation, not verified).
- **Do not compare loss to GPT-2's numbers.** Different tokenizer. Compare **bits-per-byte** = `loss / ln(2) / bytes_per_token`.
- Warning signs: loss stuck at ~10.4 (bug: targets, LR, or masking); loss spikes then NaN (fp16 overflow: lower LR, check scaler, check fp32 norms); val loss rises while train falls (data leakage is impossible here, so suspect the sampler).
- Qualitative check: every 250 steps, sample from fixed prompts and read them.

## 12. Known risks and unverified items

- Rust pipeline has not been run on real FineWeb-Edu, with a 32k vocab, or on Windows. `train_bpe` merge loop runtime at 32k vocab is unmeasured (expect minutes, single-threaded loop).
- Python `regex` and Rust `regex` could differ on exotic Unicode categories. The shards are authoritative; T1 acceptance (b) catches this for real data.
- fp16 training stability of this exact architecture on T4 is untested.
- Throughput numbers are estimates.
- The first shard is validation and comes from the first documents in the stream; it is not guaranteed to be perfectly representative.

## 13. Quick reference

- Specials (full vocab): `<|endoftext|>` 32765, `<|im_start|>` 32766, `<|im_end|>` 32767. Read from `tok.json`.
- Shards: `uint16` little-endian, no header, docs separated by EOT.
- Global batch 524,288 tokens; peak LR 6e-4; 16 layers, d 768, GQA 12/4, FFN 2048, ctx 1024.
