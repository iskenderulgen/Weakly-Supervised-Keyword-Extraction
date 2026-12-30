# Weakly-Supervised Keyword Extraction & Text Classification

[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.14-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)
[![Dataset](https://img.shields.io/badge/dataset-AG%20News-2E7D32)](https://huggingface.co/datasets/fancyzhx/ag_news)

How well can a text classifier learn when none of its training documents are labeled? This repo starts from one seed
word per class, such as `sports`, and compares seven methods from TF-IDF to Qwen3-Embedding. Each method extracts
keywords, uses them to label articles automatically, and builds a training set. The same ModernBERT classifier is then
trained on every set, so the scores mainly reflect the quality of the extraction.

## Background: the 2019 work

This repo builds on our earlier paper, Ogul, Ozcan and Hakdagli, [*Keyword Extraction Based on word Synonyms Using
WORD2VEC*](https://doi.org/10.1109/SIU.2019.8806496), SIU 2019, which used Word2Vec on Apache Spark. This project
takes the same idea to a public benchmark with ground-truth labels, adds newer methods, and runs in plain Python on one
GPU.

## Results

Each method assigns every article to its best matching class. The confidence of this label is the distance between the
scores of the best and the second best class. Two training sets are then built, both with 2,500 articles per class:

- **Broad pool:** drawn at random from the 70% of each class with the highest confidence, so it also includes less clear
  articles.
- **Most confident:** the articles of each class with the highest confidence. Their labels are more accurate for every
  method.

The table shows the test Macro-F1 of the classifier in points (0-100) on AG News, as the mean of three seeds. The best
scores are in bold.

| Method | Approach | Extraction (s) | Broad pool | Most confident |
| :--- | :--- | ---: | ---: | ---: |
| Pre-2019: TF-IDF + Rocchio | Word counts and query expansion | 1.5 | 64.1 | 72.9 |
| 2019: Word2Vec | Synonyms from word vectors trained on the corpus | 20.4 | 83.9 | 84.6 |
| 2020: BERT MLM | Words that BERT predicts for a masked seed word | 44.6 | 80.5 | 77.9 |
| 2021: SBERT (MiniLM) | Sentence embeddings close to the seed word | 29.9 | 80.7 | 83.4 |
| 2022-23: BERTopic | Topic clusters matched to the seed word | 49.1 | 87.6 | **85.7** |
| 2024-25: Model2Vec + Tokenlearn | Static embeddings distilled from a larger model | 34.8 | 77.7 | 81.2 |
| 2025-26: Qwen3-Embedding-4B | Embeddings guided by an instruction | 746.1 | **88.1** | 84.6 |

For reference, the same classifier reaches 92.3 when it is trained on 10,000 human-labeled articles and 94.5 on all
120,000. A Python version of our earlier Spark code, which uses Word2Vec with logistic regression, reaches 73.8. The last
two scores come from single runs.

- **Qwen3-Embedding has the highest score.** It is 4.2 points below the classifier trained on the same number of human
  labels.
- **BERTopic is a good balance.** It is half a point behind Qwen3-Embedding, and its extraction is 15 times faster.
- **Word2Vec is still a strong baseline here.** It scores above BERT MLM, SBERT and Model2Vec with both training sets.
- **The choice of training articles matters.** It moves a single method by up to 8.7 points, and the more accurate labels
  of the most confident articles do not always give a better classifier.

Differences of one or two points should not be treated as meaningful. The results cover one English news dataset, and some
design choices were made after earlier versions had been scored on the test set. The full tables and the findings
are in [benchmark/README.md](benchmark/README.md).

## Dataset

[AG News](https://huggingface.co/datasets/fancyzhx/ag_news) (Zhang et al., 2015) holds 120,000 training and 7,600 test
articles in four classes of equal size.

- **Seed words:** `politics` (World), `sports` (Sports), `business` (Business) and `technology` (Sci/Tech), taken from
  [LOTClass](https://arxiv.org/abs/2010.07245).
- **True labels:** used only to evaluate the methods and to train the two human-label references.
- **Terms of use:** provided for research and other non-commercial use.
- **Other data:** the data notebook also has a part for Reddit comments, which were the starting point of this project.

## Protocol

- **Training sets:** 2,500 articles per class, selected by each method without the true labels.
- **Classifier:** [ModernBERT-base](https://huggingface.co/answerdotai/ModernBERT-base), 3 epochs, with the same settings
  for every method and 10% of the training set held out for validation.
- **Metric:** Macro-F1 on the 7,600 test articles, seeds 42, 43 and 44. The extraction uses one seed.
- **Hardware:** one RTX 4090 (24 GB) and a 16-core CPU.

## Reproduce

1. **Environment:**
   ```bash
   conda create -n keyword-benchmark python=3.11
   conda activate keyword-benchmark
   pip install -r requirements.txt
   pip install --no-deps tokenlearn==0.2.1  # its dependency list limits Transformers to versions below 5.4
   ```
2. **Data:** run the AG News part of `benchmark/01_data_preparation.ipynb`.
3. **Extraction:** run the notebooks in `extraction/`, in any order. Each one saves its keywords and training sets.
4. **Classifier:** run `benchmark/02_modernbert_fine_tuning.ipynb` once for each method, training set and seed. Its settings
   `DATA_DIR`, `RUN_KEY`, `SAMPLING` and `SEED` can also be given as environment variables, so the runs can be scripted.
5. **Tables and plots:** run `benchmark/03_benchmark_evaluation.ipynb`, which writes them to `data/results/`.
6. **Tests:** `python -m pytest`.

On one RTX 4090, all extractions take about 15 minutes and the 46 classifier runs about 70 minutes of training, without
the time to load the models. The pretrained models need about 12 GB of disk space and download on first use. On a GPU
with less than 12 GB of memory, set `MODEL_ID` in `extraction/05_qwen_embedding.ipynb` to `Qwen/Qwen3-Embedding-0.6B`.

## Layout

```text
├── benchmark/
│   ├── 01_data_preparation.ipynb        # Training and test files, one part per dataset
│   ├── 02_modernbert_fine_tuning.ipynb  # Trains and tests the classifier for one training set
│   ├── 03_benchmark_evaluation.ipynb    # Collects all runs into tables and plots
│   └── README.md                        # Full results and findings
├── extraction/
│   ├── 01_tfidf_and_word2vec.ipynb      # TF-IDF, Word2Vec and the older Word2Vec + logistic regression
│   ├── 02_bert_mlm.ipynb                # BERT masked language model
│   ├── 03_sbert_and_bertopic.ipynb      # SBERT and BERTopic with the same encoder
│   ├── 04_model2vec.ipynb               # Model2Vec and Tokenlearn
│   └── 05_qwen_embedding.ipynb          # Qwen3-Embedding
├── src/
│   ├── data_utils.py                    # Model downloads, GPU helpers and Reddit preparation
│   ├── scoring_utils.py                 # Keyword selection and training set sampling
│   └── eval_utils.py                    # Metrics, averages and plots
├── tests/                               # Unit tests and short runs of all notebooks
├── data/                                # Datasets, models and results (not committed)
└── requirements.txt
```

## License and citation

Code: Apache 2.0 ([LICENSE](LICENSE)). Pretrained models keep their authors' licenses.

```bibtex
@inproceedings{8806496,
  author={Ogul, Iskender Ulgen and Ozcan, Caner and Hakdagli, Ozlem},
  booktitle={2019 27th Signal Processing and Communications Applications Conference (SIU)},
  title={Keyword Extraction Based on word Synonyms Using WORD2VEC},
  year={2019},
  pages={1-4},
  keywords={Sparks;Automobiles;Spark;Word2Vec;Word Embedding;Keyword Extraction;Text Mining},
  doi={10.1109/SIU.2019.8806496}
}
```
