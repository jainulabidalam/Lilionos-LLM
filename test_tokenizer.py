import json
import os
import struct
from pathlib import Path

import pytest

from tokenizer import Tokenizer


ARTIFACT_DIR = Path(
    os.environ.get(
        "LILIONOS_DATA",
        r"C:\Users\alama\Lilionos-kaggle-selected-output\Lilionos-LLM",
    )
)
TOKENIZER_PATH = ARTIFACT_DIR / "tok.json"
RAW_PATH = ARTIFACT_DIR / "raw" / "part_0000.jsonl"
SHARD_PATH = ARTIFACT_DIR / "shards" / "shard_val_0000.bin"


@pytest.fixture(scope="module")
def tokenizer() -> Tokenizer:
    if not TOKENIZER_PATH.is_file():
        pytest.skip(
            f"Tokenizer file not found: {TOKENIZER_PATH}. "
            "Set LILIONOS_DATA to the artifact data folder."
        )
    return Tokenizer.load(TOKENIZER_PATH)


@pytest.mark.parametrize(
    "text",
    [
        "Hello, world! It's a fine day for 12345 tests.",
        "हिन्दी भाषा में नमस्ते।",
        "বাংলা ভাষায় স্বাগতম।",
        "Emoji: 🚀🔥✨🙂",
        "First line.\n\nSecond line.\tDone.",
        "Leading     and trailing        whitespace\n\n\t",
    ],
    ids=["english", "hindi", "bengali", "emoji", "newlines", "whitespace"],
)
def test_round_trip(tokenizer: Tokenizer, text: str) -> None:
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_special_token_ids_match_tokenizer_file(tokenizer: Tokenizer) -> None:
    data = json.loads(TOKENIZER_PATH.read_text(encoding="utf-8"))
    first_special_id = 256 + len(data["merges"])

    assert (tokenizer.eot, tokenizer.im_start, tokenizer.im_end) == (
        first_special_id,
        first_special_id + 1,
        first_special_id + 2,
    )


def test_first_100_documents_match_shard_prefix(tokenizer: Tokenizer) -> None:
    missing = [path for path in (RAW_PATH, SHARD_PATH) if not path.is_file()]
    if missing:
        paths = ", ".join(str(path) for path in missing)
        pytest.skip(
            f"Shard parity needs these artifact files: {paths}. "
            "Set LILIONOS_DATA to the artifact data folder."
        )

    expected: list[int] = []
    with RAW_PATH.open(encoding="utf-8") as raw_file:
        for _ in range(100):
            line = raw_file.readline()
            assert line, "part_0000.jsonl contains fewer than 100 documents"
            document = json.loads(line)
            expected.extend(tokenizer.encode(document["text"]))
            expected.append(tokenizer.eot)

    with SHARD_PATH.open("rb") as shard_file:
        shard_prefix = shard_file.read(2 * len(expected))

    actual = [
        token_id
        for (token_id,) in struct.iter_unpack("<H", shard_prefix)
    ]
    assert len(actual) == len(expected)
    assert actual == expected
