"""Data and model helpers.

Covers the Hugging Face cache location, local model downloads, small GPU helpers, and
the preparation of the Reddit comments. Importing this module sets the cache location,
so import it before `datasets`, `transformers`, or `sentence_transformers`.
"""

from __future__ import annotations

import gc
import html
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.json as pa_json
import torch
from sklearn.model_selection import GroupShuffleSplit

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MODELS_DIR = DATA_DIR / "models"

# Keep all Hugging Face downloads inside the project folder
os.environ.setdefault("HF_HOME", str(DATA_DIR / "hf_cache"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REDDIT_LABELS = ["music", "gaming", "politics", "programming", "science"]

RUN_LABELS = {
    "2018_tfidf_rocchio": "Pre-2019 TF-IDF",
    "2019_legacy_w2v_lr": "2019 Word2Vec + LR (Legacy)",
    "2019_word2vec": "2019 Word2Vec",
    "2020_bert_mlm": "2020 BERT MLM",
    "2021_sbert": "2021 SBERT (MiniLM)",
    "2022_bertopic": "2022-23 BERTopic",
    "2024_model2vec": "2024-25 Model2Vec",
    "2025_qwen_embedding": "2025-26 Qwen3-Emb",
    "supervised_matched_10k": "Supervised Ceiling (Matched)",
    "supervised_full_120k": "Supervised Ceiling (Full)",
}


def ensure_local_model(model_id: str) -> str:
    """Download a model to `data/models` if needed, and return its local path.

    Only missing files are downloaded, and only those that PyTorch needs. Without an
    internet connection, the existing local copy is used.

    Args:
        model_id: Hugging Face repository ID, or the path of a local model folder.

    Returns:
        The local model path as a string, ready for `from_pretrained`.
    """
    if Path(model_id).is_dir():
        return model_id
    from huggingface_hub import snapshot_download  # Reads HF_HOME when it is imported

    return snapshot_download(
        model_id,
        local_dir=MODELS_DIR / model_id.split("/")[-1],
        ignore_patterns=[
            "*.bin",
            "*.h5",
            "*.msgpack",
            "*.onnx",
            "*.ot",
            "coreml/*",
            "onnx/*",
            "openvino/*",
        ],
    )


def supports_bf16() -> bool:
    """Return True if a CUDA GPU with BF16 support in hardware is available.

    Older GPUs can only emulate BF16, which is slow, so they do not count.
    """
    return torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    )


def clear_gpu_cache() -> None:
    """Free unused GPU memory.

    Delete the model first (`del model`), since memory that is still referenced cannot
    be released.
    """
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def clean_reddit_text(text: pd.Series) -> pd.Series:
    """Clean raw Reddit comments.

    Decodes HTML entities (`&gt;` becomes `>`), then removes quoted lines, URLs, and
    repeated whitespace.

    Args:
        text: Raw comment bodies.

    Returns:
        The cleaned comments with the same index. Some may be empty.
    """
    return (
        text.map(html.unescape)
        .str.replace(r"(?m)^\s*>.*$", " ", regex=True)
        .str.replace(r"https?://\S+", "", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def read_reddit_comments(path: Path, min_words: int = 10) -> pd.DataFrame:
    """Read one Reddit comment archive and keep the target subreddits.

    Deleted comments, short comments, and exact duplicates are removed. The whole file
    is read into memory, and a malformed line raises an error.

    Args:
        path: File with one JSON comment per line, optionally `.bz2` or `.gz`.
        min_words: Minimum number of words after cleaning.

    Returns:
        A DataFrame with `text`, `label` (position in `REDDIT_LABELS`), and `link_id`
        (the discussion thread).
    """
    schema = pa.schema(
        [(name, pa.string()) for name in ("body", "subreddit", "link_id")]
    )
    with pa.input_stream(str(path), compression="detect") as stream:
        table = pa_json.read_json(
            stream,
            read_options=pa_json.ReadOptions(block_size=64 << 20),
            parse_options=pa_json.ParseOptions(
                explicit_schema=schema, unexpected_field_behavior="ignore"
            ),
        )
    df = table.to_pandas()
    df["label"] = (
        df["subreddit"].str.lower().map({n: i for i, n in enumerate(REDDIT_LABELS)})
    )
    df = df[
        df["label"].notna() & ~df["body"].str.strip().isin(["[deleted]", "[removed]"])
    ]
    df = df.assign(text=clean_reddit_text(df["body"]), label=df["label"].astype(int))
    df = df[df["text"].str.split().str.len() >= min_words]
    return (
        df[["text", "label", "link_id"]].drop_duplicates("text").reset_index(drop=True)
    )


def build_reddit_splits(
    path: Path,
    train_size: int = 120_000,
    test_per_class: int = 2000,
    min_words: int = 10,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the Reddit training corpus and a balanced test set.

    Threads are split first, with 20% held out for the test set, so no thread appears in
    both parts. The training corpus keeps the natural class sizes.

    Args:
        path: Reddit archive, see `read_reddit_comments`.
        train_size: Maximum number of training comments.
        test_per_class: Number of test comments per subreddit.
        min_words: Minimum number of words per comment.
        seed: Random seed for the split and the sampling.

    Returns:
        The training and test DataFrames, each with `text` and `label`.

    Raises:
        ValueError: If a subreddit has fewer than `test_per_class` held-out comments.
    """
    df = read_reddit_comments(path, min_words)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["link_id"]))
    test_df = (
        df.iloc[test_idx].groupby("label").sample(n=test_per_class, random_state=seed)
    )
    train_df = df.iloc[train_idx].sample(
        n=min(train_size, len(train_idx)), random_state=seed
    )
    return tuple(
        d[["text", "label"]].reset_index(drop=True) for d in (train_df, test_df)
    )
