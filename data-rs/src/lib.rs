use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

pub const PRETOKENIZE_PATTERN: &str =
    r"'(?:s|t|re|ve|m|ll|d)| ?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s+";

pub const SPECIALS: [&str; 3] = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"];

#[derive(Serialize, Deserialize)]
struct TokJson {
    vocab_size: usize,
    merges: Vec<[u32; 2]>,
    specials: Vec<String>,
}

pub struct Tokenizer {
    pub vocab_size: usize,
    pub merges: Vec<[u32; 2]>,
    pub specials: Vec<String>,
    pair_ranks: HashMap<(u32, u32), usize>,
    vocab: Vec<Vec<u8>>,
    re: Regex,
}

impl Tokenizer {
    fn build(merges: Vec<[u32; 2]>, specials: Vec<String>) -> Self {
        let mut vocab: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        let mut pair_ranks = HashMap::with_capacity(merges.len());

        for (rank, &[a, b]) in merges.iter().enumerate() {
            pair_ranks.insert((a, b), rank);
            let mut token = vocab[a as usize].clone();
            token.extend_from_slice(&vocab[b as usize]);
            vocab.push(token);
        }

        for s in &specials {
            vocab.push(s.as_bytes().to_vec());
        }

        let vocab_size = vocab.len();
        let re = Regex::new(PRETOKENIZE_PATTERN).expect("valid pretokenizer regex");

        Self {
            vocab_size,
            merges,
            specials,
            pair_ranks,
            vocab,
            re,
        }
    }

    pub fn eot_id(&self) -> u32 {
        (256 + self.merges.len()) as u32
    }

    pub fn im_start_id(&self) -> u32 {
        (256 + self.merges.len() + 1) as u32
    }

    pub fn im_end_id(&self) -> u32 {
        (256 + self.merges.len() + 2) as u32
    }

    pub fn train(texts: &[String], target_vocab_size: usize) -> Self {
        let re = Regex::new(PRETOKENIZE_PATTERN).expect("valid pretokenizer regex");
        let n_merges_target = target_vocab_size.saturating_sub(256 + SPECIALS.len());

        let mut pretoken_counts: HashMap<Vec<u32>, usize> = HashMap::new();
        for text in texts {
            for m in re.find_iter(text) {
                let ids: Vec<u32> = m.as_str().as_bytes().iter().map(|&b| b as u32).collect();
                *pretoken_counts.entry(ids).or_insert(0) += 1;
            }
        }

        let mut words: Vec<(Vec<u32>, usize)> = pretoken_counts.into_iter().collect();
        let mut merges: Vec<[u32; 2]> = Vec::with_capacity(n_merges_target);

        for k in 0..n_merges_target {
            let mut pair_counts: HashMap<(u32, u32), usize> = HashMap::new();
            for (word, count) in &words {
                for w in word.windows(2) {
                    *pair_counts.entry((w[0], w[1])).or_insert(0) += *count;
                }
            }

            let best = pair_counts
                .into_iter()
                .max_by(|(p1, c1), (p2, c2)| c1.cmp(c2).then_with(|| p2.cmp(p1)));

            let Some((best_pair, best_count)) = best else {
                eprintln!("Warning: no more pairs to merge at step {k}; stopping early.");
                break;
            };
            if best_count < 2 {
                eprintln!(
                    "Warning: max pair count < 2 at step {k} (count={best_count}); stopping early."
                );
                break;
            }

            let new_id = (256 + k) as u32;
            merges.push([best_pair.0, best_pair.1]);

            for (word, _) in &mut words {
                if word.len() < 2 {
                    continue;
                }
                let mut i = 0;
                let mut write = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == best_pair.0 && word[i + 1] == best_pair.1 {
                        word[write] = new_id;
                        i += 2;
                    } else {
                        word[write] = word[i];
                        i += 1;
                    }
                    write += 1;
                }
                word.truncate(write);
            }

            if (k + 1) % 500 == 0 || k + 1 == n_merges_target {
                eprintln!("BPE train: merge {}/{}", k + 1, n_merges_target);
            }
        }

        let specials = SPECIALS.iter().map(|s| (*s).to_string()).collect();
        Self::build(merges, specials)
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for m in self.re.find_iter(text) {
            let mut ids: Vec<u32> = m.as_str().as_bytes().iter().map(|&b| b as u32).collect();
            while ids.len() >= 2 {
                let mut best_rank: Option<usize> = None;
                let mut best_pair: (u32, u32) = (0, 0);

                for w in ids.windows(2) {
                    let pair = (w[0], w[1]);
                    if let Some(&rank) = self.pair_ranks.get(&pair) {
                        if best_rank.map_or(true, |r| rank < r) {
                            best_rank = Some(rank);
                            best_pair = pair;
                        }
                    }
                }

                let Some(rank) = best_rank else {
                    break;
                };
                let new_id = (256 + rank) as u32;

                let mut i = 0;
                let mut write = 0;
                while i < ids.len() {
                    if i + 1 < ids.len() && ids[i] == best_pair.0 && ids[i + 1] == best_pair.1 {
                        ids[write] = new_id;
                        i += 2;
                    } else {
                        ids[write] = ids[i];
                        i += 1;
                    }
                    write += 1;
                }
                ids.truncate(write);
            }
            out.extend_from_slice(&ids);
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok_bytes) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(tok_bytes);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        let payload = TokJson {
            vocab_size: self.vocab_size,
            merges: self.merges.clone(),
            specials: self.specials.clone(),
        };
        serde_json::to_writer(writer, &payload).map_err(std::io::Error::other)
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let payload: TokJson =
            serde_json::from_reader(reader).map_err(std::io::Error::other)?;
        Ok(Self::build(payload.merges, payload.specials))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn english_round_trip() {
        let corpus = vec![
            "Hello, world! It's a fine day for 12345 tests.\n  Indented   text.".to_string(),
            "Hello, world! Testing BPE merges and punctuation...".to_string(),
        ];
        let tok = Tokenizer::train(&corpus, 300);
        let sample = "Hello, world! It's 2026:   testing\nnewlines.";
        let ids = tok.encode(sample);
        assert_eq!(tok.decode(&ids), sample);
    }

    #[test]
    fn bengali_hindi_emoji_round_trip() {
        let corpus = vec![
            "বাংলা ভাষা সুন্দর। हिन्दी भाषा भी। 🚀🔥✨".to_string(),
            "বাংলা ও हिन्दी একসাথে 🚀".to_string(),
        ];
        let tok = Tokenizer::train(&corpus, 320);
        let sample = "বাংলা, हिन्दी, and emojis 🚀🔥✨!";
        let ids = tok.encode(sample);
        assert_eq!(tok.decode(&ids), sample);
    }

    #[test]
    fn merge_order_lowest_rank_first() {
        // Merge 0: ('b', 'c') -> 256
        // Merge 1: ('a', 'b') -> 257
        // For "abc", lowest rank is 0 ('b','c'), so it must become ['a', 256], not [257, 'c'].
        let merges = vec![[b'b' as u32, b'c' as u32], [b'a' as u32, b'b' as u32]];
        let specials = SPECIALS.iter().map(|s| (*s).to_string()).collect();
        let tok = Tokenizer::build(merges, specials);
        let ids = tok.encode("abc");
        assert_eq!(ids, vec![b'a' as u32, 256]);
        assert_eq!(tok.decode(&ids), "abc");
    }
}
