"""Pseudo-label checks, test metrics, and plots.

True labels are used here for evaluation only. They are never passed to the extraction
methods.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def pseudo_label_diagnostics(
    samples: dict[str, pd.DataFrame], true_labels: pd.Series | np.ndarray
) -> pd.DataFrame:
    """Measure how often the pseudo-labels agree with the true labels.

    Args:
        samples: Training set per rule, see `scoring_utils.sample_pseudo_labels`.
        true_labels: True labels of the full training corpus, in corpus order.

    Returns:
        A DataFrame with the size, accuracy, and Macro-F1 of each training set.
    """
    rows = []
    for rule, df in samples.items():
        y_true = np.asarray(true_labels)[df["doc_id"]]
        rows.append(
            {
                "Sampling": rule,
                "Documents": len(df),
                "Accuracy": accuracy_score(y_true, df["pseudo_label"]),
                "Macro-F1": f1_score(y_true, df["pseudo_label"], average="macro"),
            }
        )
    return pd.DataFrame(rows)


def build_run_metrics(
    era_name: str,
    sampling: str,
    seed: int,
    test_labels: list[int] | np.ndarray,
    test_preds: list[int] | np.ndarray,
    label_names: list[str],
    train_count: int,
    extraction_seconds: float,
    train_seconds: float,
    inference_docs_per_sec: float,
    pseudo_label_accuracy: float | None = None,
) -> dict[str, Any]:
    """Compute the test scores of one run and collect its details.

    Args:
        era_name: Run key, such as "2019_word2vec" (see `data_utils.RUN_LABELS`).
        sampling: Sampling rule, or "human" or "keywords" for the reference runs.
        seed: Training seed.
        test_labels: True test labels.
        test_preds: Predicted test labels.
        label_names: Class names in label order.
        train_count: Number of training examples, including the validation part.
        extraction_seconds: Extraction time of the method.
        train_seconds: Training time of the classifier.
        inference_docs_per_sec: Test documents classified per second.
        pseudo_label_accuracy: Accuracy of the training labels, if it applies.

    Returns:
        A JSON-serializable dict with the scores and the details above.
    """
    per_class = f1_score(
        test_labels,
        test_preds,
        labels=range(len(label_names)),
        average=None,
        zero_division=0,
    )
    return {
        "era_name": era_name,
        "sampling": sampling,
        "seed": seed,
        "test_accuracy": float(accuracy_score(test_labels, test_preds)),
        "test_macro_f1": float(per_class.mean()),
        "per_class_f1": dict(zip(label_names, per_class.tolist())),
        "pseudo_label_accuracy": pseudo_label_accuracy,
        "train_count": int(train_count),
        "extraction_seconds": float(extraction_seconds),
        "train_seconds": float(train_seconds),
        "inference_docs_per_sec": float(inference_docs_per_sec),
    }


def load_runs(outputs_dir: Path, run_labels: dict[str, str]) -> pd.DataFrame:
    """Load the saved metrics of all runs.

    Args:
        outputs_dir: Folder with one subfolder per run key.
        run_labels: Display name per run key, which also sets the order of the rows.

    Returns:
        A DataFrame with one row per method, sampling rule, and seed. It is empty if no
        metrics were found.
    """
    paths = [
        p
        for key in run_labels
        for p in sorted(Path(outputs_dir).glob(f"{key}/metrics_*.json"))
    ]
    runs = pd.json_normalize([json.loads(p.read_text(encoding="utf-8")) for p in paths])
    if len(runs):
        runs.insert(0, "Method", runs["era_name"].map(run_labels))
    return runs


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Average the runs of each method and sampling rule over the seeds.

    Args:
        runs: One row per run, see `load_runs`.

    Returns:
        A DataFrame with the mean scores and the standard deviation of Macro-F1. The
        standard deviation is missing if there is only one run.
    """
    per_class = {
        f"{c.split('.', 1)[1]} F1": (c, "mean")
        for c in runs
        if c.startswith("per_class_f1.")
    }
    return (
        runs.groupby(["Method", "sampling"], sort=False)
        .agg(
            **{
                "Runs": ("seed", "size"),
                "Extract (s)": ("extraction_seconds", "first"),
                "Pseudo-Label Acc": ("pseudo_label_accuracy", "first"),
                "Test Accuracy": ("test_accuracy", "mean"),
                "Test Macro-F1": ("test_macro_f1", "mean"),
                "Std": ("test_macro_f1", "std"),
                **per_class,
            }
        )
        .reset_index()
        .rename(columns={"sampling": "Sampling"})
    )


def plot_benchmark(
    runs: pd.DataFrame, sampling_rules: list[str], save_path: Path
) -> Path:
    """Plot test Macro-F1 and pseudo-label accuracy for every method.

    Bars show the mean over the seeds, and error bars show the standard deviation.
    Reference runs, such as the supervised ceilings, are drawn as horizontal lines.

    Args:
        runs: One row per run, see `load_runs`.
        sampling_rules: Sampling rules to compare. Other runs are treated as references.
        save_path: Path of the image file.

    Returns:
        The path of the saved image.
    """
    is_method = runs["sampling"].isin(sampling_rules)
    panels = [
        ("test_macro_f1", "Test Macro-F1"),
        ("pseudo_label_accuracy", "Pseudo-Label Accuracy"),
    ]
    with sns.axes_style("whitegrid"):
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), sharey=True)
        for ax, (column, title) in zip(axes, panels):
            sns.barplot(
                runs[is_method],
                x="Method",
                y=column,
                hue="sampling",
                hue_order=sampling_rules,
                errorbar="sd",
                palette=["#4c78a8", "#f58518"],
                legend="auto" if ax is axes[0] else False,
                ax=ax,
            )
            ax.set(title=title, xlabel="", ylabel="Score", ylim=(0, 1.0))
            ax.tick_params(axis="x", rotation=25)
        references = (
            runs[~is_method].groupby("Method", sort=False)["test_macro_f1"].mean()
        )
        for (name, score), style in zip(references.items(), ["-.", "--", ":"]):
            axes[0].axhline(
                score,
                linestyle=style,
                color="#444",
                linewidth=1.4,
                label=f"{name} ({score:.3f})",
            )
        axes[0].legend(loc="lower right", fontsize=8)
        fig.tight_layout()
    return _save_figure(fig, save_path)


def plot_confusion_matrices(
    era_preds: dict[str, np.ndarray],
    test_labels: list[int] | np.ndarray,
    label_names: list[str],
    save_path: Path,
) -> Path:
    """Plot one confusion matrix per method.

    Each row sums to 1, so the diagonal shows the recall of each class.

    Args:
        era_preds: Predicted test labels per method.
        test_labels: True test labels.
        label_names: Class names in label order.
        save_path: Path of the image file.

    Returns:
        The path of the saved image.
    """
    ncols = min(3, len(era_preds))
    nrows = int(np.ceil(len(era_preds) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.8 * nrows))
    axes_arr = np.atleast_1d(axes).ravel()
    labels = list(range(len(label_names)))

    for ax, (title, preds) in zip(axes_arr, era_preds.items()):
        cm = confusion_matrix(test_labels, preds, labels=labels, normalize="true")
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            xticklabels=label_names,
            yticklabels=label_names,
            cbar=False,
            ax=ax,
        )
        ax.set(title=title, xlabel="Predicted", ylabel="True")
    for ax in axes_arr[len(era_preds) :]:
        ax.axis("off")
    fig.tight_layout()
    return _save_figure(fig, save_path)


def _save_figure(fig: plt.Figure, save_path: Path) -> Path:
    """Save a figure, close it to free memory, and return its path."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path
