"""Tests for the keyword candidates, keyword selection, sampling, and seed masking."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from src import scoring_utils


def test_candidates_are_frequent_words_and_word_pairs():
    """Rare terms, terms in almost every document, and stop words are left out."""
    texts = ["news of the football stadium 42"] * 5 + ["news and a rare goal"] * 4
    assert scoring_utils.extract_corpus_candidates(texts) == [
        "football",
        "football stadium",
        "news football",
        "stadium",
    ]


def test_keywords_fit_one_class_and_differ_from_each_other():
    """Keywords fit their class, add variety, and do not repeat the seed or class name.

    For the seed word "politics" of the class "World", the first two candidates contain
    the word stem or the class name. "elections" repeats "election", and "trade" is also
    close to "business". All four are closer to the seed word than "diplomacy", which
    should still be selected.
    """
    candidates = {
        "political party": [0.99, 0.00, 0.100, 0.100],
        "world leaders": [0.98, 0.00, -0.100, 0.170],
        "election": [0.95, 0.00, 0.312, 0.000],
        "elections": [0.94, 0.00, 0.341, 0.000],
        "trade": [0.93, 0.36, -0.074, 0.000],
        "diplomacy": [0.88, 0.00, 0.000, 0.475],
    }
    keywords = scoring_utils.select_diverse_keywords(
        list(candidates),
        normalize(list(candidates.values())),
        np.eye(2, 4),
        ["politics", "business"],
        ["World", "Business"],
        top_k=2,
    )
    assert [x["keyword"] for x in keywords["World"]] == ["election", "diplomacy"]


def test_sampling_matches_a_direct_calculation():
    """Labels, margins, and both sampling rules agree with z-scores computed by hand.

    The classes have different score levels and spreads, so skipping the z-scores or
    ranking by the top score instead of the margin would select other documents.
    """
    rng = np.random.default_rng(0)
    scores = rng.normal([0.0, 2.0, -1.0], [1.0, 0.3, 2.0], size=(300, 3))
    scores[::25] = 0.0  # No evidence for any class
    texts = [f"doc {i}" for i in range(300)]

    kept = [i for i in range(300) if i % 25]
    z = (scores[kept] - scores[kept].mean(axis=0)) / scores[kept].std(axis=0)
    second, first = np.sort(z, axis=1)[:, -2:].T
    expected = pd.DataFrame(
        {"label": z.argmax(axis=1), "margin": first - second}, index=kept
    ).sort_values("margin", ascending=False)

    samples = scoring_utils.sample_pseudo_labels(texts, scores, budget_per_class=20)
    for df in samples.values():
        assert df["text"].tolist() == [texts[i] for i in df["doc_id"]]
        np.testing.assert_allclose(
            df["confidence"], expected.loc[df["doc_id"], "margin"], rtol=1e-4
        )
    for label, group in expected.groupby("label"):
        picked = {
            rule: set(df.loc[df["pseudo_label"] == label, "doc_id"])
            for rule, df in samples.items()
        }
        assert picked["confident"] == set(group.index[:20])
        assert len(picked["broad"]) == 20
        assert picked["broad"] <= set(group.index[: int(len(group) * 0.70)])
        assert not picked["broad"] <= set(
            group.index[:30]
        )  # Not only the top documents

    again = scoring_utils.sample_pseudo_labels(texts, scores, budget_per_class=20)
    pd.testing.assert_frame_equal(samples["broad"], again["broad"])

    # Classes that are smaller than the budget are used whole
    whole = scoring_utils.sample_pseudo_labels(texts, scores, budget_per_class=300)
    assert sorted(whole["broad"]["doc_id"]) == kept


def test_seed_masking_keeps_a_window_around_the_first_mention():
    """The mask stays near the start, even if the seed word appears late in a long text.

    Otherwise the mask could be cut off when the text is shortened for BERT.
    """
    texts = [
        "The Sports league opened its sports season.",
        "filler " * 90 + "The sports championship ended.",
        "No match here.",
    ]
    assert scoring_utils.mask_seed_occurrences(texts, "sports") == [
        "The [MASK] league opened its sports season.",
        "filler " * 39 + "The [MASK] championship ended.",
    ]
    assert len(scoring_utils.mask_seed_occurrences(texts, "sports", max_samples=1)) == 1
