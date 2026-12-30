# Detailed Results on AG News

This page holds the full tables and the findings. The [main README](../README.md) gives a short overview. Scores are between 0 and 1, and differences are given in points, where one point is 0.01. The best score of each column is in bold, without counting the classifiers trained on human labels.

## Scores per Class

All methods use the 120,000 training articles of AG News without their labels, and one seed word per class. The scores come from the 7,600 test articles. Each method selects 2,500 pseudo-labeled documents per class, which gives 10,000 training documents. Documents that score the same for every class are skipped because they give no evidence, and the remaining class scores are scaled to z-scores. The training documents are then drawn at random from a broad pool, the top 70% of each class ranked by confidence margin, which is the distance between the scores of the two best classes.

| Method | Extract (s) | Test Accuracy | Test Macro-F1 | World F1 | Sports F1 | Business F1 | Sci/Tech F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Pre-2019 TF-IDF + Rocchio | 1.5 | 0.6466 | 0.6415 ± 0.0046 | 0.6641 | 0.7883 | 0.5403 | 0.5731 |
| 2019 Word2Vec + LR (Legacy) † | 20.4 | 0.7492 | 0.7378 | 0.7818 | 0.8088 | 0.7507 | 0.6100 |
| 2019 Word2Vec | 20.4 | 0.8407 | 0.8394 ± 0.0055 | 0.8376 | 0.9127 | 0.7977 | 0.8095 |
| 2020 BERT MLM | 44.6 | 0.8061 | 0.8050 ± 0.0081 | 0.8255 | 0.9128 | 0.7276 | 0.7543 |
| 2021 SBERT (MiniLM) | 29.9 | 0.8087 | 0.8071 ± 0.0026 | 0.7956 | 0.9447 | 0.7475 | 0.7407 |
| 2022-23 BERTopic | 49.1 | 0.8766 | 0.8761 ± 0.0051 | 0.8811 | 0.9598 | 0.8226 | 0.8411 |
| 2024-25 Model2Vec + Tokenlearn | 34.8 | 0.7785 | 0.7775 ± 0.0050 | 0.7846 | 0.9169 | 0.7014 | 0.7069 |
| 2025-26 Qwen3-Embedding-4B | 746.1 | **0.8814** | **0.8809 ± 0.0019** | **0.8814** | **0.9655** | **0.8249** | **0.8521** |
| *Supervised Ceiling (Matched 10k)* | - | 0.9226 | 0.9226 ± 0.0014 | 0.9298 | 0.9768 | 0.8867 | 0.8972 |
| *Supervised Ceiling (Full 120k)* † | - | 0.9446 | 0.9446 | 0.9563 | 0.9884 | 0.9130 | 0.9207 |

Scores are means over three classifier training seeds (42, 43, and 44), and Macro-F1 is given with its standard deviation. Rows marked with † come from a single run. Extraction times were measured one notebook at a time on locally cached models (RTX 4090, 16-core CPU). They do not include the time to load a pretrained model, except for Model2Vec, which loads its teacher model during the distillation.

The table also includes three reference points.

- **2019 Word2Vec + LR (Legacy):** A Python version of our earlier Spark pipeline, which trains `LogisticRegression` on the vectors of single keywords. The `StringIndexer` frequency-order and test-stopword bugs of the Spark notebooks are fixed, and some settings differ, such as 100 instead of 50 vector dimensions. Its scores are therefore not those of the original system.
- **Supervised Ceiling (Matched 10k):** The same classifier trained on 10,000 articles with true labels (2,500 per class), which is the size of the pseudo-labeled training sets. As in every run, 10% of the training set is held out for validation.
- **Supervised Ceiling (Full 120k):** The same classifier trained on all 120,000 training articles with true labels.

## Effect of the Sampling Rule

A second option is to train on the 2,500 most confident documents per class instead of drawing from the broad pool. We trained the classifier with both rules for every method. The extraction step and the three seeds are the same in both cases.

| Method | Pseudo-label accuracy, broad pool | Pseudo-label accuracy, most confident | Macro-F1, broad pool | Macro-F1, most confident | Difference (points) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pre-2019 TF-IDF + Rocchio | 0.6840 | 0.7753 | 0.6415 ± 0.0046 | 0.7288 ± 0.0102 | -8.7 |
| 2019 Word2Vec | 0.9043 | **0.9740** | 0.8394 ± 0.0055 | 0.8458 ± 0.0150 | -0.6 |
| 2020 BERT MLM | 0.8271 | 0.8965 | 0.8050 ± 0.0081 | 0.7794 ± 0.0113 | +2.6 |
| 2021 SBERT (MiniLM) | 0.8533 | 0.9304 | 0.8071 ± 0.0026 | 0.8336 ± 0.0086 | -2.6 |
| 2022-23 BERTopic | 0.9285 | 0.9626 | 0.8761 ± 0.0051 | **0.8575 ± 0.0092** | +1.9 |
| 2024-25 Model2Vec + Tokenlearn | 0.8213 | 0.9208 | 0.7775 ± 0.0050 | 0.8120 ± 0.0013 | -3.5 |
| 2025-26 Qwen3-Embedding-4B | **0.9488** | 0.9624 | **0.8809 ± 0.0019** | 0.8459 ± 0.0055 | +3.5 |

Both tables come from `ag_news_summary.md` and `ag_news_runs.csv`, which the evaluation notebook writes from the saved runs.

## Findings

1. **The choice of method matters most, and the sampling rule also has a clear effect.** With the broad pool, the methods differ by up to 23.9 points, while changing the sampling rule moves a single method by up to 8.7 points. The broad pool improves Qwen3-Embedding by 3.5 points, BERT MLM by 2.6 points, and BERTopic by 1.9 points. It lowers TF-IDF by 8.7 points, Model2Vec by 3.5 points, and SBERT by 2.6 points, while Word2Vec changes by less than one point. For this reason, the ranking of the methods should be read together with the sampling rule.
2. **Qwen3-Embedding with the broad pool has the highest mean score.** Its lead over BERTopic is only half a point (0.8809 and 0.8761). With the most confident documents, BERTopic is about one point ahead (0.8575 and 0.8459).
3. **BERTopic offers a good balance between score and speed.** Its extraction step takes 49 seconds, compared with 746 seconds for Qwen3-Embedding, and it is the second best method with the broad pool. Its keywords also fit their classes, such as `elections` for World and `gold medal` for Sports, although some of them name a single event or company.
4. **Word2Vec is a strong baseline on this news dataset.** It has a higher mean score than BERT MLM, SBERT, and Model2Vec under both rules, although its lead over SBERT is only 1.2 points with the most confident documents. Newer methods therefore do not always give better results in this setting. Training ModernBERT on Word2Vec pseudo-labels improves on the legacy Word2Vec and logistic regression baseline by 10.2 points (0.7378 to 0.8394).
5. **More accurate pseudo-labels do not always give a better classifier.** The most confident documents have more accurate pseudo-labels for every method, yet BERT MLM, BERTopic, and Qwen3-Embedding score lower when trained on them. A possible reason is that these documents cover a narrower part of each class, although we did not test this directly.
6. **A gap to human labels remains.** The best mean score (0.8809) is 4.2 points below the same classifier trained on 10,000 human-labeled documents (0.9226). Training on all 120,000 labeled articles raises this ceiling to 0.9446.
