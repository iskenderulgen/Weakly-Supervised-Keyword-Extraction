"""Keyword selection and pseudo-label sampling shared by all extraction notebooks.

Each method produces a matrix with one score per document and class. The functions here
turn these scores into training sets in the same way for every method.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import StandardScaler

TOKEN_PATTERN = r"(?u)\b[a-zA-Z]{3,}\b"

# Share of each class (ranked by confidence) that training documents are drawn from.
# 0.0 means the most confident documents only.
SAMPLING_RULES = {"broad": 0.70, "confident": 0.0}


def extract_corpus_candidates(
    texts: list[str],
    max_candidates: int = 10_000,
    ngram_range: tuple[int, int] = (1, 2),
) -> list[str]:
    """Collect the most frequent words and word pairs of a corpus as keyword candidates.

    Only alphabetic words of three or more letters are used, and English stop words are
    left out. Terms that appear in fewer than 5 documents or in over 85% of them are
    skipped.

    Args:
        texts: Unlabeled documents.
        max_candidates: Maximum number of candidates, chosen by corpus frequency.
        ngram_range: Shortest and longest term length in words.

    Returns:
        The candidates in lowercase and alphabetical order.
    """
    vectorizer = CountVectorizer(
        stop_words="english",
        ngram_range=ngram_range,
        min_df=5,
        max_df=0.85,
        max_features=max_candidates,
        token_pattern=TOKEN_PATTERN,
    )
    return vectorizer.fit(texts).get_feature_names_out().tolist()


def select_diverse_keywords(
    candidates: list[str],
    cand_embs: np.ndarray,
    seed_embs: np.ndarray,
    seed_words: list[str],
    label_names: list[str],
    top_k: int = 50,
    mmr_lambda: float = 0.65,
    overlap_penalty: float = 0.45,
    pool_limit: int = 400,
) -> dict[str, list[dict]]:
    """Select keywords that fit one class, differ from other classes, and vary.

    Candidates are first ranked by their similarity to the seed word, minus a penalty
    for similarity to the closest other class. Variants of the seed word and the class
    name are skipped. Maximal Marginal Relevance (MMR) then picks keywords one at a time
    and lowers the score of those close to earlier picks.

    Args:
        candidates: Candidate terms, see `extract_corpus_candidates`.
        cand_embs: Unit-length candidate embeddings, one row per candidate.
        seed_embs: Unit-length seed embeddings, one row per class.
        seed_words: One seed word per class.
        label_names: Class names in the same order as `seed_words`.
        top_k: Number of keywords per class.
        mmr_lambda: Weight of class fit against variety (1.0 ignores variety).
        overlap_penalty: Weight of the similarity to the closest other class.
        pool_limit: Number of top-ranked candidates that MMR chooses from.

    Returns:
        For each class name, a list of `{"keyword", "score"}` in the order of selection.
        The score is the cosine similarity to the seed word.
    """
    sim = cand_embs @ seed_embs.T
    keywords = {}
    for c, (seed_word, name) in enumerate(zip(seed_words, label_names)):
        closest_other = np.delete(sim, c, axis=1).max(axis=1)
        fit = sim[:, c] - overlap_penalty * closest_other
        stem = seed_word.lower()[:5]
        pool = [
            i
            for i in np.argsort(-fit)[:pool_limit]
            if stem not in candidates[i] and name.lower() not in candidates[i]
        ]
        picked = [pool.pop(0)]
        while pool and len(picked) < top_k:
            redundancy = (cand_embs[pool] @ cand_embs[picked].T).max(axis=1)
            mmr = mmr_lambda * fit[pool] - (1.0 - mmr_lambda) * redundancy
            picked.append(pool.pop(int(mmr.argmax())))
        keywords[name] = [
            {"keyword": candidates[i], "score": float(sim[i, c])} for i in picked
        ]
    return keywords


def keyword_table(keywords: dict[str, list[dict]], top_n: int = 8) -> pd.DataFrame:
    """Show the first keywords of each class.

    Args:
        keywords: For each class name, a list of `{"keyword", "score"}`.
        top_n: Number of keywords to show.

    Returns:
        A DataFrame with one column per class.
    """
    return pd.DataFrame(
        {
            name: pd.Series([x["keyword"] for x in items[:top_n]])
            for name, items in keywords.items()
        }
    ).fillna("")


def sample_pseudo_labels(
    texts: list[str], score_matrix: np.ndarray, budget_per_class: int, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Label documents with their best class and build one training set per rule.

    Documents that score the same for every class are skipped, since they give no
    evidence. The scores of each class are then converted to z-scores (mean 0, standard
    deviation 1), so that a class with generally high scores does not attract most of
    the documents. This also moves the predicted classes towards similar sizes, which
    suits a balanced corpus better than an imbalanced one.

    Documents are ranked by the margin between their two best classes. Each rule in
    `SAMPLING_RULES` sets the share of a class, from the top of this ranking, that the
    training documents are drawn from at random. With 0.0, the documents with the
    largest margins are used.

    Args:
        texts: Unlabeled documents.
        score_matrix: Array of shape (documents, classes), where higher is better.
        budget_per_class: Number of documents per class. A smaller class is used whole.
        seed: Random seed for the sampling.

    Returns:
        For each rule, a DataFrame with `doc_id` (position in `texts`), `text`,
        `pseudo_label`, and `confidence` (the margin).
    """
    scores = np.asarray(score_matrix, dtype=np.float32)
    has_evidence = np.ptp(scores, axis=1) > 0
    z = StandardScaler().fit_transform(scores[has_evidence])
    second, best = np.sort(z, axis=1)[:, -2:].T
    docs = pd.DataFrame({"doc_id": range(len(texts)), "text": texts})[has_evidence]
    ranked = docs.assign(
        pseudo_label=z.argmax(axis=1), confidence=best - second
    ).sort_values("confidence", ascending=False, kind="stable")

    samples = {}
    for rule, share in SAMPLING_RULES.items():
        parts = []
        for label, group in ranked.groupby("pseudo_label"):
            pool = group.head(max(budget_per_class, int(len(group) * share)))
            if len(pool) > budget_per_class:
                rng = np.random.default_rng(seed + label)
                pool = pool.sample(budget_per_class, random_state=rng)
            parts.append(pool)
        samples[rule] = pd.concat(parts, ignore_index=True)
    return samples


def mask_seed_occurrences(
    texts: list[str],
    seed: str,
    mask_token: str = "[MASK]",
    max_samples: int = 500,
    window_words: int = 40,
    seed_rng: int = 42,
) -> list[str]:
    """Find documents that mention a seed word and replace the word with a mask token.

    Only the first mention in each document is masked, and the text is cut to a window
    around it. The masked texts are used to ask BERT which words fit in that position.

    Args:
        texts: Unlabeled documents.
        seed: Seed word, matched as a whole word in any letter case.
        mask_token: Mask token of the language model.
        max_samples: Maximum number of documents, sampled at random.
        window_words: Number of words kept on each side of the mask.
        seed_rng: Random seed for the sampling.

    Returns:
        The masked texts, or an empty list if the word does not appear.
    """
    pattern = re.compile(rf"\b{re.escape(seed)}\b", flags=re.IGNORECASE)
    matches = [m for m in map(pattern.search, texts) if m]
    if len(matches) > max_samples:
        picked = np.random.default_rng(seed_rng).choice(
            len(matches), size=max_samples, replace=False
        )
        matches = [matches[i] for i in picked]
    return [
        " ".join(
            [
                *m.string[: m.start()].split()[-window_words:],
                mask_token,
                *m.string[m.end() :].split()[:window_words],
            ]
        )
        for m in matches
    ]


def save_era_outputs(
    out_dir: Path | str,
    era_name: str,
    model_id: str,
    keywords: dict[str, list[dict[str, Any]]],
    samples: dict[str, pd.DataFrame],
    extraction_seconds: float,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Save the results of one extraction method.

    Writes `keywords.json`, one `pseudo_labels_<rule>.parquet` per sampling rule, and
    `extract_meta.json`. Existing files with these names are overwritten.

    Args:
        out_dir: Output folder, which is created if needed.
        era_name: Run key, such as "2019_word2vec" (see `data_utils.RUN_LABELS`).
        model_id: Name of the model used.
        keywords: Keywords per class name.
        samples: Training set per sampling rule, see `sample_pseudo_labels`.
        extraction_seconds: Measured extraction time.
        metadata: Extra details to store, which must be JSON serializable.

    Returns:
        The output folder.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "keywords.json").write_text(json.dumps(keywords, indent=2), encoding="utf-8")
    for rule, df in samples.items():
        df.to_parquet(out / f"pseudo_labels_{rule}.parquet", index=False)
    meta = {
        "era_name": era_name,
        "model_id": model_id,
        "extraction_seconds": float(extraction_seconds),
        "pseudo_label_count": {rule: len(df) for rule, df in samples.items()},
        "metadata": metadata or {},
    }
    (out / "extract_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out
