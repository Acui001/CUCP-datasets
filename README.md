# CUCP: Chinese Urban Park Comment Dataset

Chinese documentation: [README_zh.md](README_zh.md)  
Manuscript status: under review; a final paper citation and DOI are not yet available.

CUCP contains **103,831 Chinese urban park review records**. Each record has a
binary sentiment label and one of six dominant experience-aspect labels. The
repository contains the corpus CSV, the label arrays, the fixed benchmark
partition, and the experiment code. Please read [Data license and scope](DATA_LICENSE.md)
before reusing any material: the license for author-created annotations and
split files does not automatically extend to third-party review text.

## Dataset at a glance

| Experience aspect | Total | Positive | Negative |
| --- | ---: | ---: | ---: |
| Touch | 10,411 | 7,548 | 2,863 |
| Vision | 76,279 | 61,406 | 14,873 |
| Taste | 5,488 | 4,158 | 1,330 |
| Smell | 1,769 | 1,612 | 157 |
| Sound | 2,014 | 1,712 | 302 |
| Management & Service | 7,870 | 6,639 | 1,231 |
| **Total** | **103,831** | **83,075** | **20,756** |

The CSV is **GBK-encoded** and has three columns: `评论` (review text), `情绪极性`
(sentiment: `0` negative, `1` positive), and `体验` (experience aspect). The six
values in `体验` are `视觉`, `触觉`, `味觉`, `嗅觉`, `听觉`, and `服务`;
`服务` corresponds to Management & Service. These are the labels actually stored
in this release; `中性` is not an experience-aspect label in this CSV.

## Collection and processing overview

The study collected reviews from Dianping, Ctrip, and Xiaohongshu about 12
urban parks. The figure below summarizes the reported collection and
processing workflow. Its stopword-removal branch is **optional** for word
frequency analysis. The Transformer benchmarks read the stored review text and
did not apply an additional stopword-removal step.

![Overview of the CUCP collection and processing workflow](img/CUCP_prosess.png)

[Open the original vector PDF](img/CUCP_prosess.pdf). The figure is illustrative;
its short example reviews are not a separate downloadable sample dataset.

## Files and alignment

| Path | Description |
| --- | --- |
| [`data_CUCP.csv`](data_CUCP.csv) | 103,831 reviews and their two labels, in the row order used by all arrays and indices; this is the benchmark input. |
| [`data_CUCP_no_stopwords.csv`](data_CUCP_no_stopwords.csv) | Optional Jieba-based stopword-removed text variant; same 103,831 rows, labels, and row order. |
| [`data_CUCP_no_stopwords.manifest.json`](data_CUCP_no_stopwords.manifest.json) | Source/output hashes, processing settings, and counts for the derived variant. |
| [`utils/make_stopword_version.py`](utils/make_stopword_version.py) | Script that regenerates the derived variant from `data_CUCP.csv`. |
| [`utils/cucp_benchmark_splits/all_emotion_labels.npy`](utils/cucp_benchmark_splits/all_emotion_labels.npy) | Sentiment labels in CSV row order. |
| [`utils/cucp_benchmark_splits/all_sensory_labels.npy`](utils/cucp_benchmark_splits/all_sensory_labels.npy) | Six-class experience-aspect labels in CSV row order. |
| [`utils/cucp_benchmark_splits/train_indices.npy`](utils/cucp_benchmark_splits/train_indices.npy) | 62,298 zero-based training-row indices. |
| [`utils/cucp_benchmark_splits/val_indices.npy`](utils/cucp_benchmark_splits/val_indices.npy) | 20,766 zero-based validation-row indices. |
| [`utils/cucp_benchmark_splits/test_indices.npy`](utils/cucp_benchmark_splits/test_indices.npy) | 20,767 zero-based test-row indices. |
| [`utils/`](utils/) | Experiment scripts and training utilities. |
| [`img/`](img/) | Workflow figure in PDF and PNG formats. |

The indices refer to data rows **after the CSV header**, starting at zero.
The three partitions do not overlap and together cover all 103,831 rows.
The two `.npy` label arrays were checked against the corresponding CSV columns
in row order. Do not sort, deduplicate, or otherwise reorder the CSV before
applying these indices.

The optional stopword-removed CSV was generated with Jieba 0.42.1 using a
conservative list of 12 function words defined in `utils/make_stopword_version.py`.
Negation and sentiment-intensity words such as `不` and `很` were retained.
Tokens were concatenated without added spaces, and punctuation was retained.
To regenerate the file from the repository root, run:

```bash
python utils/make_stopword_version.py --force
```

Only the review-text column changes; the labels and fixed split indices remain
aligned. The published benchmark metrics were obtained from `data_CUCP.csv`,
not from this optional variant. Stopword removal can change meaning, so the
variant should not be treated as an equivalent evaluation input.

For the public release, two training-partition reviews (data rows 40,868 and
90,417, counted from one after the header) had `@` account mentions removed.
No records or labels were removed, and all split indices remain unchanged.
The reported model runs used the text before these two release redactions;
retraining on the released CSV may therefore differ slightly.

To load the data with Python:

```python
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(".")
data = pd.read_csv(root / "data_CUCP.csv", encoding="gbk")
splits = root / "utils" / "cucp_benchmark_splits"
train_idx = np.load(splits / "train_indices.npy")
val_idx = np.load(splits / "val_indices.npy")
test_idx = np.load(splits / "test_indices.npy")
test_reviews = data.iloc[test_idx]
```

## Experiment code

The entry point is [`utils/run_experiments.py`](utils/run_experiments.py). It
accepts `--csv`, `--seeds`, `--experiment`, and `--output-root`. For example:

```bash
python utils/run_experiments.py --csv data_CUCP.csv --seeds 42 --experiment bert-sentiment
```

Eight model/task configurations and seeds `42`, `52`, `62`, `72`, and `82` are
defined in the scripts. The code expects locally available pretrained model
checkpoints under `model/bert-base-chinese/`,
`model/chinese-electra-base-discriminator/`,
`model/chinese-roberta-wwm-ext/`, and `model/chinese-xlnet-base/`. **Those model
files are not included here.** The pinned Python dependencies are listed in
[`requirements.txt`](requirements.txt). In the activated CUCP environment,
install them from the repository root:

```bash
python -m pip install -r requirements.txt
```

The requirements file selects the PyTorch CUDA 11.8 wheel; use a compatible
NVIDIA driver and GPU for training. The repository does not include the
per-seed output files or trained weights.

## Licensing and citation

- The author-owned code in `utils/` uses the root [MIT license](LICENSE).
- The author-created annotation labels and benchmark-split files use
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode), within
  the precise scope set out in [DATA_LICENSE.md](DATA_LICENSE.md).
- The review text in `data_CUCP.csv` and the third-party material in the
  workflow figure are **outside both licenses**. The project has permission
  to distribute the review text, but this repository does not grant users a
  CC BY 4.0 or MIT sublicense to that third-party content. See
  [DATA_LICENSE.md](DATA_LICENSE.md) for the scope statement.

Please identify the dataset as **CUCP: Chinese Urban Park Comment Dataset**, cite
this repository, and cite the associated paper when its final bibliographic
details become available. Reusers should state which release and split they
used and whether they modified the files.

Questions: **acuicuiemail@163.com**.
