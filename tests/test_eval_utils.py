"""Test for the pseudo-label checks and the averages over runs."""

import json

import pandas as pd
import pytest

from src import eval_utils


def test_diagnostics_and_averages_over_seeds(tmp_path):
    """Scores of saved runs agree with values computed by hand."""
    samples = {
        "broad": pd.DataFrame({"doc_id": [0, 1, 2, 3], "pseudo_label": [0, 0, 1, 1]}),
        "confident": pd.DataFrame({"doc_id": [3, 0], "pseudo_label": [1, 0]}),
    }
    diag = eval_utils.pseudo_label_diagnostics(samples, pd.Series([0, 1, 1, 1]))
    assert diag["Accuracy"].tolist() == [0.75, 1.0]
    assert diag["Macro-F1"].tolist() == pytest.approx([(2 / 3 + 0.8) / 2, 1.0])
    assert diag["Documents"].tolist() == [4, 2]

    # Save two seeds for one method and one reference run, then average them
    y_true = [0, 0, 1, 1]
    for key, sampling, seed, preds in [
        ("w2v", "broad", 42, [0, 1, 1, 1]),
        ("w2v", "broad", 43, y_true),
        ("w2v", "confident", 42, y_true),
        ("ceiling", "human", 42, y_true),
    ]:
        metrics = eval_utils.build_run_metrics(
            key, sampling, seed, y_true, preds, ["Sports", "Tech"], 100, 5, 10, 300, 0.7
        )
        (tmp_path / key).mkdir(exist_ok=True)
        (tmp_path / key / f"metrics_{sampling}_s{seed}.json").write_text(
            json.dumps(metrics), encoding="utf-8"
        )
    names = {"w2v": "2019 Word2Vec", "ceiling": "Supervised Ceiling"}
    summary = eval_utils.summarize_runs(eval_utils.load_runs(tmp_path, names))
    assert summary[["Method", "Sampling", "Runs"]].values.tolist() == [
        ["2019 Word2Vec", "broad", 2],
        ["2019 Word2Vec", "confident", 1],
        ["Supervised Ceiling", "human", 1],
    ]
    # Seed 42 confuses one document, which gives an F1 of 2/3 and 0.8, and seed 43 none
    first = (2 / 3 + 0.8) / 2
    broad = summary.iloc[0]
    assert broad["Test Accuracy"] == pytest.approx((0.75 + 1.0) / 2)
    assert broad["Test Macro-F1"] == pytest.approx((first + 1.0) / 2)
    assert broad["Std"] == pytest.approx((1.0 - first) / 2**0.5)
    assert broad["Sports F1"] == pytest.approx((2 / 3 + 1.0) / 2)
    assert broad["Tech F1"] == pytest.approx((0.8 + 1.0) / 2)
