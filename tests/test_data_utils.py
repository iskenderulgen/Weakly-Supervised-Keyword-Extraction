"""Test for the Reddit preparation."""

import json

import pandas as pd

from src import data_utils


def test_build_reddit_splits_cleans_text_and_separates_threads(tmp_path):
    """Comments are cleaned and filtered, no thread is in both splits, and runs repeat.

    The cleaned comments have exactly 10 words, which is the default minimum.
    """
    rows = [
        {
            "body": f"&gt; quoted text\n\nDetailed {sub}  comment {t} {i} with enough words &amp; more https://example.com/{i}",
            "subreddit": sub.title(),
            "link_id": f"t3_{sub}_{t}",
            "score": i,
        }
        for sub in data_utils.REDDIT_LABELS
        for t in range(20)
        for i in range(4)
    ]
    rows += [
        rows[0],  # exact duplicate
        {"body": "[deleted]", "subreddit": "music", "link_id": "t3_x"},
        {"body": "short lol", "subreddit": "politics", "link_id": "t3_x"},
        {
            "body": "A long comment about cooking pasta tonight at home with friends.",
            "subreddit": "AskReddit",
            "link_id": "t3_y",
        },
    ]
    path = tmp_path / "RC"
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    df = data_utils.read_reddit_comments(path)
    assert len(df) == 400 and df["text"].is_unique
    assert df["text"].iloc[0] == "Detailed music comment 0 0 with enough words & more"

    sizes = dict(train_size=100, test_per_class=2)
    train_df, test_df = data_utils.build_reddit_splits(path, **sizes)
    assert list(train_df.columns) == list(test_df.columns) == ["text", "label"]
    assert len(train_df) == 100
    assert test_df["label"].value_counts().to_dict() == {c: 2 for c in range(5)}
    # The first four words name the thread, and no thread may appear in both splits
    thread = lambda d: set(d["text"].str.split().str[:4].str.join(" "))
    assert thread(train_df).isdisjoint(thread(test_df))

    for first, second in zip(
        (train_df, test_df), data_utils.build_reddit_splits(path, **sizes)
    ):
        pd.testing.assert_frame_equal(first, second)
