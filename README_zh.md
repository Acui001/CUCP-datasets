# CUCP：中国城市公园用户评论数据集

English documentation: [README.md](README.md)  
论文状态：审稿中，暂无最终论文引用格式或 DOI。

CUCP 包含 **103,831 条中文城市公园评论记录**。每条记录有一个二分类情绪标签，以及
六类中的一个主导体验方面标签。本目录包含评论 CSV、标签数组、固定基准划分和实验代码。
使用前请阅读[数据许可及适用范围](DATA_LICENSE.md)：自制标注与划分文件的许可**不会自动
覆盖**第三方平台评论原文。

## 数据集概况

| 体验方面 | 总数 | 正面 | 负面 |
| --- | ---: | ---: | ---: |
| 触觉 | 10,411 | 7,548 | 2,863 |
| 视觉 | 76,279 | 61,406 | 14,873 |
| 味觉 | 5,488 | 4,158 | 1,330 |
| 嗅觉 | 1,769 | 1,612 | 157 |
| 听觉 | 2,014 | 1,712 | 302 |
| 管理与服务 | 7,870 | 6,639 | 1,231 |
| **合计** | **103,831** | **83,075** | **20,756** |

CSV 使用 **GBK 编码**，包含 `评论`、`情绪极性`、`体验` 三列。`情绪极性` 的
`0` 为负面，`1` 为正面；`体验` 的实际取值为 `视觉`、`触觉`、`味觉`、
`嗅觉`、`听觉`、`服务`。其中 `服务` 对应论文中的“管理与服务（M&S）”；
本版 CSV 的体验方面列**没有** `中性` 标签。

## 采集与处理概览

研究从大众点评、携程、小红书采集有关 12 座城市公园的评论。下图概述论文所报告的
采集与处理流程。图中的“去停用词”分支用于**可选的词频分析**；Transformer
基准直接读取 CSV 中保存的评论文本，没有额外去停用词。

![CUCP 评论采集与处理流程](img/CUCP_prosess.png)

[查看原始矢量 PDF](img/CUCP_prosess.pdf)。图中的简短评论仅用于说明流程，
不是另一个单独发布的示例数据集。

## 文件及行顺序

| 路径 | 内容 |
| --- | --- |
| [`data_CUCP.csv`](data_CUCP.csv) | 103,831 条评论及两种标签；行顺序与数组、索引一致；论文基准实验使用此文件。 |
| [`data_CUCP_no_stopwords.csv`](data_CUCP_no_stopwords.csv) | 可选的 Jieba 去停用词文本版本；103,831 行、标签和行顺序不变。 |
| [`data_CUCP_no_stopwords.manifest.json`](data_CUCP_no_stopwords.manifest.json) | 衍生版本的来源与输出哈希、处理参数和计数。 |
| [`utils/make_stopword_version.py`](utils/make_stopword_version.py) | 从 `data_CUCP.csv` 重新生成去停用词版本的脚本。 |
| [`utils/cucp_benchmark_splits/all_emotion_labels.npy`](utils/cucp_benchmark_splits/all_emotion_labels.npy) | 与 CSV 逐行对应的情绪标签。 |
| [`utils/cucp_benchmark_splits/all_sensory_labels.npy`](utils/cucp_benchmark_splits/all_sensory_labels.npy) | 与 CSV 逐行对应的六类体验方面标签。 |
| [`utils/cucp_benchmark_splits/train_indices.npy`](utils/cucp_benchmark_splits/train_indices.npy) | 62,298 个训练集行索引，从 0 开始。 |
| [`utils/cucp_benchmark_splits/val_indices.npy`](utils/cucp_benchmark_splits/val_indices.npy) | 20,766 个验证集行索引。 |
| [`utils/cucp_benchmark_splits/test_indices.npy`](utils/cucp_benchmark_splits/test_indices.npy) | 20,767 个测试集行索引。 |
| [`utils/`](utils/) | 实验脚本与训练工具。 |
| [`img/`](img/) | 流程图 PDF 和 PNG。 |

索引指向 CSV **表头后的数据行**。三个划分互不重叠，合计覆盖 103,831 行；两个
`.npy` 标签数组已与 CSV 对应列逐行核对。使用固定划分前，不要对 CSV 排序、去重或
调整行顺序。

可选的去停用词版本使用 Jieba 0.42.1，并按脚本中列出的 12 个常见虚词
处理；保留“不”“很”等影响情感含义的词。处理后直接拼接词元，不额外插入空格，
也保留标点。从仓库根目录重新生成：

```bash
python utils/make_stopword_version.py --force
```

此版本只改变评论文本，标签和固定划分索引仍逐行对应。论文中的基准结果使用
`data_CUCP.csv`，**没有**使用去停用词版本；去停用词可能改变语义，不能把两版
视为完全等价的评估输入。

公开版对训练集中的两条评论（表头后从 1 开始计数的数据行 40,868 和 90,417）
删除了 `@` 账号提及。没有删除记录或修改标签，固定划分索引保持不变。
论文报告的模型实验使用这两处发布前删改之前的文本；用公开版 CSV 重新训练时，
结果可能存在细微差异。

Python 读取示例：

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

## 实验代码

入口为 [`utils/run_experiments.py`](utils/run_experiments.py)，支持 `--csv`、
`--seeds`、`--experiment` 和 `--output-root`。例如：

```bash
python utils/run_experiments.py --csv data_CUCP.csv --seeds 42 --experiment bert-sentiment
```

脚本定义了八个模型与任务组合，使用 `42`、`52`、`62`、`72`、`82` 五个随机种子。
运行前需自行准备本地预训练模型目录：`model/bert-base-chinese/`、
`model/chinese-electra-base-discriminator/`、`model/chinese-roberta-wwm-ext/`、
`model/chinese-xlnet-base/`。**本目录没有附带这些模型文件。**Python 依赖版本见
[`requirements.txt`](requirements.txt)。激活 CUCP 环境后，在仓库根目录执行：

```bash
python -m pip install -r requirements.txt
```

该文件指定 PyTorch CUDA 11.8 安装包；训练时需使用兼容的 NVIDIA 驱动和显卡。
本目录未附带各随机种子的实验输出或训练后权重。

## 许可与引用

- `utils/` 中作者拥有权利的代码使用根目录的 [MIT 许可](LICENSE)。
- 作者自制标注和固定划分文件采用
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/legalcode)，具体范围见
  [DATA_LICENSE.md](DATA_LICENSE.md)。
- `data_CUCP.csv` 中的第三方评论原文及流程图里的第三方素材**不属于上述两个许可**。
  项目已确认可以分发评论文本，但本仓库不因此向使用者授予针对第三方内容的
  CC BY 4.0 或 MIT 再许可；详见 [DATA_LICENSE.md](DATA_LICENSE.md)。

引用时请注明 **CUCP：中国城市公园用户评论数据集**、本仓库，以及论文发表后的正式
文献信息；同时说明使用的发布版本、划分及修改情况。

联系方式：**acuicuiemail@163.com**。
