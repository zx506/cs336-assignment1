import os
import json
from typing import BinaryIO
import regex as re
from collections import Counter
from multiprocessing import Pool
#helper函数
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))
#helper函数
def pre_tokenization(file_path, start, end, special_tokens):
    
    # removing special token before pre-tokenization
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end-start)
        chunk = chunk_bytes.decode("utf-8", errors="ignore")
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    pattern = "|".join(re.escape(tok) for tok in special_tokens)
    parts = re.split(pattern, chunk)
    counts = Counter()
    for part in parts:
        for match in re.finditer(PAT, part):
            pre_token = match.group()
            pre_token_bytes = pre_token.encode("utf-8")
            counts[pre_token_bytes] += 1
    return counts

def train_BPETokenizer(input_path, vocab_size, special_tokens : list[str]):
    with open(input_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    tasks=[]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        tasks+=[(input_path, start, end, special_tokens)]

    with Pool(processes=num_processes) as pool:
        result = pool.starmap(pre_tokenization, tasks)
    total_counts = Counter()
    for counts in result:
        total_counts.update(counts)
    token_sequences = {}
    for pre_token_bytes in total_counts:
        token_sequences[pre_token_bytes] = tuple(pre_token_bytes[i:i+1] for i in range(len(pre_token_bytes)))


    size = 256
    merges = []
    vocab: dict[int, bytes] = {}
    for i in range(256):
        vocab[i] = bytes([i])
    for tok in special_tokens:
        vocab[size] = tok.encode("utf-8")
        size +=1

    while size < vocab_size:
        pair_counts = Counter()
        for pre_token_bytes, sequence in token_sequences.items():
            for i in range(len(sequence) - 1):
                pair_counts[(sequence[i], sequence[i+1])] += total_counts[pre_token_bytes]
        if not pair_counts:
            break
        
        best_pair = max(pair_counts, key=lambda pair: (pair_counts[pair], pair))
        vocab[size] = best_pair[0] + best_pair[1]
        merges.append(best_pair)
        size += 1
        for pre_token_bytes, sequence in token_sequences.items():
            new_sequence = []
            i = 0
            while i < len(sequence):
                if i<len(sequence) - 1 and(sequence[i], sequence[i+1]) == best_pair:
                    new_sequence.append(sequence[i]+sequence[i+1])
                    i+=2
                else:
                    new_sequence.append(sequence[i])
                    i+=1
            token_sequences[pre_token_bytes] =tuple(new_sequence)   

        
    return vocab, merges

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens or []
        self.inverse_vocab = {token_bytes: token_id for token_id, token_bytes in vocab.items()}
        self.merges_rank = {pair: rank for rank, pair in enumerate(merges)}
    def decode(self, token_ids):
        decode_bytes_list = []
        for token_id in token_ids:
            if token_id not in self.vocab:
                raise ValueError(f"Token ID {token_id} not found in vocabulary.")
            decode_bytes_list.append(self.vocab[token_id])

        return b"".join(decode_bytes_list).decode("utf-8", errors="ignore")
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        with open(vocab_filepath, "r", encoding="utf-8") as f:
            vocab_json = json.load(f)
            vocab = {int(token_id): bytes.fromhex(token_hex) for token_id, token_hex in vocab_json.items()}

        with open(merges_filepath, "r", encoding="utf-8") as f:
            merges_json = json.load(f)
            merges = [(bytes.fromhex(left_hex), bytes.fromhex(right_hex)) for left_hex, right_hex in merges_json]

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)
    def bpe_merge(self, sequence):
        i = 0
        
        while 1:
            index = -1
            min_rank = float("inf")
            while 1:
                if i >= len(sequence) - 1:
                    i = 0
                    break
                pair = sequence[i], sequence[i+1]
                if pair in self.merges_rank and self.merges_rank[pair] < min_rank:
                    min_rank = self.merges_rank[pair]
                    index = i
                    i += 1
                else:
                    i += 1
            if index == -1:
                break
            sequence = sequence[:index] + (sequence[index] + sequence[index+1],) + sequence[index+2:]
        return sequence
    #text是原文本，可以包含special tokens，special_tokens是特殊token列表
    #specil tokens是特殊字符列表
    def encode(self, text):
        tokens = []
        PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
        if self.special_tokens:
            sorted_special_tokens = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "|".join(re.escape(tok) for tok in sorted_special_tokens)
            parts = re.split(f"({pattern})", text)
        else:
            parts = [text]
        for part in parts:
            if part in self.special_tokens:
                tokens.append(self.inverse_vocab[part.encode("utf-8")])
            else:
                for match in re.finditer(PAT, part):
                    match_bytes = match.group().encode("utf-8")
                    sequence = tuple(match_bytes[i:i+1] for i in range(len(match_bytes)))
                    merged_sequence = self.bpe_merge(sequence)
                    for token_bytes in merged_sequence:
                        if token_bytes in self.inverse_vocab:
                            tokens.append(self.inverse_vocab[token_bytes])
                        else:
                            raise ValueError(f"Token {token_bytes} not found in vocabulary.")
        return tokens
