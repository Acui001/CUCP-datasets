# CUCP-datasets

**CUCP: A Chinese User Comment Dataset Focused on Urban Parks**

*Status: Under review*

中文版说明见 [README_zh.md](README_zh.md)。

## Dataset described in the revised manuscript

The revised manuscript describes 103,831 Chinese urban park reviews.
Each review has one sentiment label (Positive or Negative) and one
experience-aspect label. The two benchmark tasks are binary sentiment
classification and six-class, single-label experience-aspect classification.

| Sensory Category | Total | Positive | Negative |
|------------------|------:|---------:|---------:|
| Touch | 10,411 | 7,548 | 2,863 |
| Vision | 76,279 | 61,406 | 14,873 |
| Taste | 5,488 | 4,158 | 1,330 |
| Smell | 1,769 | 1,612 | 157 |
| Sound | 2,014 | 1,712 | 302 |
| Management & Service (M&S) | 7,870 | 6,639 | 1,231 |
| **Total** | **103,831** | **83,075** | **20,756** |

## Data processing

The reported Transformer benchmarks used the stored review text with
stopwords retained. Stopword removal is an optional step for
word-frequency analysis.

## Files currently available

- [demo_CUCP.csv](demo_CUCP.csv) — a small sample illustrating the data format.
- [all_sensory_labels.npy](all_sensory_labels.npy) — an archived label array.
- [train_indices.npy](train_indices.npy),
  [val_indices.npy](val_indices.npy), and
  [test_indices.npy](test_indices.npy) — archived split-index arrays.

The archived arrays are currently provided as reference files. Their
alignment with the row order and six-class labels of the revised
103,831-review benchmark has not yet been verified.

## Data availability and licensing

The full review text is not currently available through this repository.
Permission to redistribute the third-party review text has not been
confirmed. Training code and per-seed outputs are not included in the
current repository.

The proposed license for author-created materials eligible for release
is CC BY 4.0. This proposed license does not cover third-party review
text or its processed variants.

## Contact

For questions about CUCP, contact acuicuiemail@163.com.
