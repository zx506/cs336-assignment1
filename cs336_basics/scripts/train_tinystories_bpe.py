
from cs336_basics.tokenizer import train_BPETokenizer

import json

from pathlib import Path
def train_tinystories_bpe(input_path: str, vocab_size: int = 10000):
    """
    Ensure that the special tokens are added to the vocabulary and not
    merged with other tokens.
    """

    
    vocab, merges = train_BPETokenizer(
        input_path=input_path,
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>"],
    )

    vocab_json = {
    str(token_id): token_bytes.hex()
    for token_id, token_bytes in vocab.items()
    }
    merges_json = [
        [left.hex(), right.hex()]
        for left, right in merges
    ]


    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    with open(PROJECT_ROOT / "cs336_basics/scripts" / "tinystories_vocab.json", "w", encoding="utf-8") as f:
        json.dump(vocab_json, f, indent=2)
    with open(PROJECT_ROOT / "cs336_basics/scripts" / "tinystories_merges.json", "w", encoding="utf-8") as f:
        json.dump(merges_json, f, indent=2)

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    input_path = PROJECT_ROOT / "data" / "TinyStoriesV2-GPT4-valid.txt"
    print(f"Training BPE tokenizer on {input_path}...")
    train_tinystories_bpe(input_path=input_path, vocab_size=10000)
    print(f"Training BPE tokenizer over!!!!!")
