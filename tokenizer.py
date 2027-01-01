import json
from pathlib import Path

import regex


PRETOKENIZE_PATTERN = (
    r"'(?:s|t|re|ve|m|ll|d)| ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+"
)


class Tokenizer:
    def __init__(
        self,
        vocab_size: int,
        merges: list[tuple[int, int]],
        specials: list[str],
    ) -> None:
        self.vocab_size = vocab_size
        self.eot = 256 + len(merges)
        self.im_start = self.eot + 1
        self.im_end = self.eot + 2
        self._pair_ranks = {pair: rank for rank, pair in enumerate(merges)}
        self._vocab = [bytes([value]) for value in range(256)]

        for left, right in merges:
            if left >= len(self._vocab) or right >= len(self._vocab):
                raise ValueError(f"Merge references an unknown token: {(left, right)}")
            self._vocab.append(self._vocab[left] + self._vocab[right])

        self._vocab.extend(token.encode("utf-8") for token in specials)
        if len(self._vocab) != vocab_size:
            raise ValueError(
                f"Tokenizer data declares vocab_size={vocab_size}, "
                f"but defines {len(self._vocab)} tokens"
            )

        self._pretokenizer = regex.compile(PRETOKENIZE_PATTERN)
        self._cache: dict[str, list[int]] = {}

    @classmethod
    def load(cls, path: str | Path) -> "Tokenizer":
        with Path(path).open(encoding="utf-8") as tok_file:
            data = json.load(tok_file)

        merges = [tuple(map(int, pair)) for pair in data["merges"]]
        if any(len(pair) != 2 for pair in merges):
            raise ValueError("Every merge must contain exactly two token ids")
        specials = list(data["specials"])
        if len(specials) != 3:
            raise ValueError("Tokenizer data must define exactly three special tokens")

        return cls(int(data["vocab_size"]), merges, specials)

    def _encode_pretoken(self, word: str) -> list[int]:
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        ids = list(word.encode("utf-8"))
        while len(ids) >= 2:
            best_rank: int | None = None
            best_pair: tuple[int, int] | None = None

            for left, right in zip(ids, ids[1:]):
                pair = (left, right)
                rank = self._pair_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair

            if best_rank is None or best_pair is None:
                break

            merged_id = 256 + best_rank
            merged: list[int] = []
            index = 0
            while index < len(ids):
                if (
                    index + 1 < len(ids)
                    and (ids[index], ids[index + 1]) == best_pair
                ):
                    merged.append(merged_id)
                    index += 2
                else:
                    merged.append(ids[index])
                    index += 1
            ids = merged

        self._cache[word] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        encoded: list[int] = []
        for match in self._pretokenizer.finditer(text):
            encoded.extend(self._encode_pretoken(match.group()))
        return encoded

    def decode(self, ids: list[int]) -> str:
        decoded = bytearray()
        for token_id in ids:
            if not 0 <= token_id < len(self._vocab):
                raise ValueError(f"Unknown token id: {token_id}")
            decoded.extend(self._vocab[token_id])
        return decoded.decode("utf-8", errors="replace")
