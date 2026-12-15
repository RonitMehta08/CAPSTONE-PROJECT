"""One pinned, keyless MiniLM snapshot for tickets, policies and recall."""

from functools import cache

import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@cache
def encoder():
    torch.set_num_threads(3)
    directory = snapshot_download(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision=REVISION,
        allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
    )
    return SentenceTransformer(directory, device="cpu", local_files_only=True)


def embed(texts):
    vectors = encoder().encode(list(texts), show_progress_bar=False)
    assert vectors.shape == (len(texts), 384)
    return vectors


if __name__ == "__main__":
    print(embed(["Care policy"]).shape)
