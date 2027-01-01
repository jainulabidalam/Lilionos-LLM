import json
import os
import sys
from pathlib import Path
from datasets import load_dataset

MAX_DOCS = 20_000  # Set to None for full run
DOCS_PER_FILE = 50_000
OUT_DIR = Path("raw")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        name="sample-10BT",
        split="train",
        streaming=True,
    )

    file_idx = 0
    docs_in_file = 0
    total_docs = 0
    out_f = None

    try:
        for row in ds:
            if MAX_DOCS is not None and total_docs >= MAX_DOCS:
                break

            if out_f is None or docs_in_file >= DOCS_PER_FILE:
                if out_f is not None:
                    out_f.close()
                out_path = OUT_DIR / f"part_{file_idx:04d}.jsonl"
                out_f = out_path.open("w", encoding="utf-8")
                file_idx += 1
                docs_in_file = 0

            text = row.get("text", "")
            out_f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
            docs_in_file += 1
            total_docs += 1

            if total_docs % 5_000 == 0:
                print(f"Streamed {total_docs} docs...", flush=True)
    finally:
        if out_f is not None:
            out_f.close()

    print(f"Done. Wrote {total_docs} docs across {file_idx} file(s) in {OUT_DIR}.")


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)
