import os
from typing import BinaryIO
import regex as re
from collections import Counter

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

def pre_tokenization(file_path, start, end):
    
    # removing special token before pre-tokenization
    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end-start)
        chunk = chunk_bytes.decode("utf-8", errors="ignore")
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    special_token = "<|endoftext|>"
    pattern = re.escape(special_token)
    parts = re.split(pattern, chunk)
    counts = Counter()
    for part in parts:
        for match in re.finditer(PAT, part):
            pre_token = match.group()
            pre_token_bytes = pre_token.encode("utf-8")
            counts[pre_token_bytes] += 1
    return counts
# ## Usage
# with open(..., "rb") as f:
#     num_processes = 4
#     boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

#     # The following is a serial implementation, but you can parallelize this
#     # by sending each start/end pair to a set of processes.
#     for start, end in zip(boundaries[:-1], boundaries[1:]):
#         f.seek(start)
#         chunk = f.read(end - start).decode("utf-8", errors="ignore")
#         # Run pre-tokenization on your chunk and store the counts for each pre-token

from multiprocessing import Pool
if __name__ == "__main__":
    file_path = "data/pg100.txt"
    with open(file_path, "rb") as f:
        num_processes = 4
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    tasks=[]
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        tasks+=[(file_path, start, end)]

    with Pool(processes=num_processes) as pool:
        result = pool.starmap(pre_tokenization, tasks)
    total_counts = Counter()
    for counts in result:
        total_counts.update(counts)
    token_sequences = {}
    for pre_token_bytes in total_counts:
        token_sequences[pre_token_bytes] = tuple(pre_token_bytes[i:i+1] for i in range(len(pre_token_bytes)))


    vocab_size = 1000
    size = 256
    merges = []
    while size < vocab_size:
        pair_counts = Counter()
        for pre_token_bytes, sequence in token_sequences.items():
            for i in range(len(sequence) - 1):
                pair_counts[(sequence[i], sequence[i+1])] += total_counts[pre_token_bytes]

        best_pair = max(pair_counts, key=pair_counts.get)

        for pre_token_bytes, sequence in token_sequences.items():
            new_sequence = []
            for i in range(len(sequence) - 1):
                if (sequence[i], sequence[i+1]) == best_pair:
                    new_sequence.append(sequence[i]+sequence[i+1])
                    i+=1
                else:
                    new_sequence.append(sequence[i])
            token_sequences[pre_token_bytes] =tuple(new_sequence)   
        size += 1
        merges.append(best_pair)

