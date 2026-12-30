"""Run all notebooks on a tiny Reddit file, with tiny replacements for every download.

These tests check that the notebooks run from start to end and write valid files. They
do not check the quality of the results, since the model has random weights.
"""

import functools
import json
import re
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import BertConfig, BertForMaskedLM, PreTrainedTokenizerFast

from src import data_utils

ROOT = Path(__file__).resolve().parent.parent
TOPICS = {
    "music": "band guitar album singer concert melody drummer chorus orchestra lyrics",
    "gaming": "console player quest arcade controller level shooter puzzle boss joystick",
    "politics": "senate election president congress vote policy campaign governor party debate",
    "programming": "python compiler function variable algorithm debugger software code library syntax",
    "science": "physics chemistry biology experiment theory laboratory molecule telescope neuron fossil",
}
SMALL = {"TOP_K": 5, "BUDGET_PER_CLASS": 10}


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory) -> str:
    """Folder with a tiny BERT model that knows the words of the test comments."""
    folder = tmp_path_factory.mktemp("tiny_model")
    special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    words = special + " ".join([*TOPICS, *TOPICS.values()]).split()
    tokenizer = Tokenizer(
        WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    names = ["pad_token", "unk_token", "cls_token", "sep_token", "mask_token"]
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, **dict(zip(names, special))
    ).save_pretrained(folder)
    config = BertConfig(
        vocab_size=len(words),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
    )
    torch.manual_seed(0)
    BertForMaskedLM(config).save_pretrained(folder)
    return str(folder)


@pytest.fixture
def data_dir(tmp_path, tiny_model, monkeypatch) -> Path:
    """Dataset folder that the data preparation notebook wrote from 150 comments."""
    monkeypatch.setattr(data_utils, "ensure_local_model", lambda model_id: tiny_model)
    monkeypatch.setattr(
        data_utils,
        "build_reddit_splits",
        functools.partial(data_utils.build_reddit_splits, test_per_class=2),
    )
    news = {
        split: Dataset.from_dict({"text": list("abcd") * n, "label": [0, 1, 2, 3] * n})
        for split, n in (("train", 2), ("test", 1))
    }
    monkeypatch.setattr("datasets.load_dataset", lambda name: news)
    rng = np.random.default_rng(0)
    comments = [
        {
            "body": f"{topic} {' '.join(rng.permutation(words.split()))} people today {i}",
            "subreddit": topic,
            "link_id": f"{topic}_{i % 15}",
        }
        for topic, words in TOPICS.items()
        for i in range(30)
    ]
    raw = tmp_path / "RC"
    raw.write_text("\n".join(json.dumps(c) for c in comments), encoding="utf-8")
    folder = tmp_path / "reddit"
    run_notebook(
        "benchmark/01_data_preparation.ipynb",
        AG_NEWS_DIR=tmp_path / "ag_news",
        REDDIT_DIR=folder,
        RAW_COMMENTS=raw,
    )
    return folder


def run_notebook(path: str, **settings) -> None:
    """Run the code cells of a notebook in order, after changing some of its settings.

    Args:
        path: Notebook path relative to the project folder.
        settings: New value for a `NAME = ...` line. A name that the notebook does not
            set exactly once fails the test, so renamed settings are noticed.
    """
    cells = nbformat.read(ROOT / path, as_version=4).cells
    code = "\n\n".join(c.source for c in cells if c.cell_type == "code")
    for name, value in settings.items():
        value = f"Path({str(value)!r})" if isinstance(value, Path) else repr(value)
        code, count = re.subn(rf"(?m)^{name} = .*", lambda _: f"{name} = {value}", code)
        assert count == 1, f"{path} sets {name} {count} times"
    exec(compile(code, path, "exec"), {})


def test_data_preparation_writes_both_datasets(data_dir):
    """Each part saves its own dataset, with one seed word per class."""
    for folder, classes in [(data_dir.parent / "ag_news", 4), (data_dir, 5)]:
        seeds = json.loads((folder / "seeds.json").read_text(encoding="utf-8"))
        assert len(seeds["label_names"]) == len(seeds["seed_words"]) == classes
        train, test = (
            pd.read_parquet(folder / f"{split}.parquet") for split in ("train", "test")
        )
        assert list(train) == list(test) == ["text", "label"]
        assert set(train["label"]) == set(test["label"]) == set(range(classes))
        assert len(train) > len(test)


@pytest.mark.parametrize(
    "notebook, run_keys, settings",
    [
        ("01_tfidf_and_word2vec", ["2018_tfidf_rocchio", "2019_word2vec"], {}),
        ("02_bert_mlm", ["2020_bert_mlm"], {}),
        (
            "03_sbert_and_bertopic",
            ["2021_sbert", "2022_bertopic"],
            {"MIN_TOPIC_SIZE": 5},
        ),
        ("04_model2vec", ["2024_model2vec"], {"PCA_DIMS": 16}),
        ("05_qwen_embedding", ["2025_qwen_embedding"], {}),
    ],
)
def test_extraction_notebook_writes_valid_outputs(
    notebook, run_keys, settings, data_dir
):
    """Every method saves keywords for each class and both training sets."""
    run_notebook(f"extraction/{notebook}.ipynb", DATA_DIR=data_dir, **SMALL, **settings)
    for key in run_keys:
        out = data_dir / "outputs" / key
        keywords = json.loads((out / "keywords.json").read_text(encoding="utf-8"))
        assert list(keywords) == list(TOPICS) and all(keywords.values())
        meta = json.loads((out / "extract_meta.json").read_text(encoding="utf-8"))
        for rule in ("broad", "confident"):
            df = pd.read_parquet(out / f"pseudo_labels_{rule}.parquet")
            assert list(df) == ["doc_id", "text", "pseudo_label", "confidence"]
            assert len(df) == meta["pseudo_label_count"][rule] > 0
            assert df.notna().all(axis=None)


def test_fine_tuning_and_evaluation_notebooks(data_dir, tmp_path, monkeypatch):
    """The classifier trains on pseudo-labels and true labels, and all runs are reported.

    The evaluation must also work before all runs are finished.
    """
    results = tmp_path / "results"
    evaluate = functools.partial(
        run_notebook,
        "benchmark/03_benchmark_evaluation.ipynb",
        DATA_DIR=data_dir,
        RESULTS_DIR=results,
    )
    evaluate()  # No outputs yet
    run_notebook("extraction/01_tfidf_and_word2vec.ipynb", DATA_DIR=data_dir, **SMALL)
    evaluate()  # Only the legacy baseline has test scores

    # Change the settings through environment variables, as described in the README
    monkeypatch.setenv("DATA_DIR", str(data_dir))
    monkeypatch.setenv("SAMPLING", "confident")
    monkeypatch.setenv("SEED", "43")
    for run_key, run_name in [
        ("2018_tfidf_rocchio", "confident_s43"),
        ("supervised_matched_10k", "human_s43"),
    ]:
        monkeypatch.setenv("RUN_KEY", run_key)
        run_notebook("benchmark/02_modernbert_fine_tuning.ipynb")
        preds = np.load(data_dir / "outputs" / run_key / f"test_preds_{run_name}.npy")
        assert preds.shape == (10,)
    assert not list(
        (data_dir / "models").glob("modernbert_*")
    )  # Checkpoints are deleted

    evaluate()
    runs = pd.read_csv(results / "reddit_runs.csv")
    assert runs["era_name"].tolist() == [
        "2018_tfidf_rocchio",
        "2019_legacy_w2v_lr",
        "supervised_matched_10k",
    ]
    assert "nan" not in (results / "reddit_summary.md").read_text(encoding="utf-8")
    assert {p.name for p in results.glob("*.png")} == {
        "reddit_benchmark.png",
        "reddit_confusion_matrices.png",
    }
