import os
import random
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, matthews_corrcoef
from torch.utils.data import Dataset
import seaborn as sns


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch for a reproducible training run."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)

def calculate_test_accuracy(model, test_loader, device):
    model.eval()
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for input_ids, attention_mask, token_type_ids, labels in test_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            token_type_ids = token_type_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            preds = F.softmax(logits, dim=1).argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

    test_acc = total_correct / len(test_loader.dataset)
    return test_acc


# Modify calculate_test_accuracy to handle three items in the DataLoader
def calculate_test_accuracy_no_token_type_ids(model, test_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    return accuracy


import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from typing import Tuple, Optional, List


@lru_cache(maxsize=2)
def _read_csv_cached(file_path, size, modified_ns):
    try:
        return pd.read_csv(file_path, encoding='utf-8-sig')
    except UnicodeDecodeError:
        return pd.read_csv(file_path, encoding='gbk')


def read_csv_cached(file_path):
    stat = os.stat(file_path)
    return _read_csv_cached(os.path.abspath(file_path), stat.st_size, stat.st_mtime_ns)


def encode_cached(tokenizer, text, max_length):
    """Reuse identical tokenization within one experiment and tokenizer."""
    if not hasattr(tokenizer, '_cucp_encode_cache'):
        @lru_cache(maxsize=120000)
        def cached(value, length):
            return tokenizer.encode_plus(
                value, add_special_tokens=True, max_length=length,
                padding='max_length', truncation=True, return_tensors='pt'
            )
        tokenizer._cucp_encode_cache = cached
    return tokenizer._cucp_encode_cache(text, max_length)


class Dataset_sentiment(Dataset):
    """情绪极性数据集"""

    def __init__(self, tokenizer, file_path, indices=None, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        raw_data = read_csv_cached(file_path)

        if indices is not None:
            self.data = raw_data.iloc[indices].reset_index(drop=True)
            print(f"[情绪数据集] 从 {len(raw_data)} 条中选择了 {len(self.data)} 条")
        else:
            self.data = raw_data

        self.classes = ['positive', 'negative']

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = str(self.data.loc[idx, '评论'])
        label = int(self.data.loc[idx, '情绪极性'])

        inputs = encode_cached(self.tokenizer, text, self.max_length)

        return (
            inputs['input_ids'].squeeze(0),
            inputs['attention_mask'].squeeze(0),
            inputs['token_type_ids'].squeeze(0),
            torch.tensor(label, dtype=torch.long)
        )


class Dataset_sensory(Dataset):
    """感官数据集"""

    def __init__(self, tokenizer, file_path, indices=None, max_length=128):
        self.tokenizer = tokenizer
        self.max_length = max_length
        raw_data = read_csv_cached(file_path)

        if indices is not None:
            original_indices =  raw_data.index
            mask = np.isin(original_indices, indices)
            self.data =  raw_data[mask].reset_index(drop=True)
            print(f"[感官数据集] 从 {len(raw_data)} 条中选择了 {len(self.data)} 条")
        else:
            self.data =  raw_data

        self.label_column = "体验" if "体验" in raw_data.columns else "感官"
        self.label_map = {"视觉": 0, "触觉": 1, "味觉": 2, "嗅觉": 3, "听觉": 4, "服务": 5, "中性": 5}
        self.classes = ['Visual', 'Touch', 'Taste', 'Smell', 'Hearing', 'Neutral']
        print("数据中出现的所有感官标签:", raw_data[self.label_column].unique())
        print(f"标签列中是否存在空值: {raw_data[self.label_column].isnull().sum()}")
    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = str(self.data.loc[idx, '评论'])
        label = self.label_map[str(self.data.loc[idx, self.label_column])]

        inputs = encode_cached(self.tokenizer, text, self.max_length)

        return (
            inputs['input_ids'].squeeze(0),
            inputs['attention_mask'].squeeze(0),
            inputs['token_type_ids'].squeeze(0),
            torch.tensor(label, dtype=torch.long)
        )


class DataSplitLoader:
    """统一的数据划分加载器"""

    def __init__(self, indices_dir='data_splits'):
        """
        Args:
            indices_dir: 存放 train/val/test 索引文件的目录
        """
        self.indices_dir = indices_dir
        self.train_indices = None
        self.val_indices = None
        self.test_indices = None

    def load_indices(self):
        """加载预保存的索引文件"""
        self.train_indices = np.load(f'{self.indices_dir}/train_indices.npy')
        self.val_indices = np.load(f'{self.indices_dir}/val_indices.npy')
        self.test_indices = np.load(f'{self.indices_dir}/test_indices.npy')

        print("=" * 50)
        print("数据划分统计:")
        print(f"  训练集: {len(self.train_indices)} 样本")
        print(f"  验证集: {len(self.val_indices)} 样本")
        print(f"  测试集: {len(self.test_indices)} 样本")
        print("=" * 50)

        return self.train_indices, self.val_indices, self.test_indices

    def create_datasets(self, tokenizer, file_path, task_type='sentiment', max_length=128):
        """
        创建训练、验证、测试数据集

        Args:
            tokenizer: BERT tokenizer
            file_path: CSV数据文件路径
            task_type: 任务类型，'sentiment' 或 'sensory'
            max_length: 最大序列长度

        Returns:
            train_dataset, val_dataset, test_dataset
        """
        if self.train_indices is None:
            self.load_indices()

        # 选择对应的Dataset类
        if task_type == 'sentiment':
            DatasetClass = Dataset_sentiment
        elif task_type == 'sensory':
            DatasetClass = Dataset_sensory
        else:
            raise ValueError(f"不支持的任务类型: {task_type}")

        # 创建三个数据集
        train_dataset = DatasetClass(tokenizer, file_path, indices=self.train_indices, max_length=max_length)
        val_dataset = DatasetClass(tokenizer, file_path, indices=self.val_indices, max_length=max_length)
        test_dataset = DatasetClass(tokenizer, file_path, indices=self.test_indices, max_length=max_length)

        return train_dataset, val_dataset, test_dataset

    def create_dataloaders(self, tokenizer, file_path, task_type='sentiment',
                           batch_size=64, max_length=128,
                           debug_mode=False, debug_size=1000,
                           num_workers=0, seed=42):
        """
        一键创建 DataLoader

        Args:
            tokenizer: BERT tokenizer
            file_path: CSV数据文件路径
            task_type: 任务类型
            batch_size: 批次大小
            max_length: 最大序列长度
            debug_mode: 是否开启调试模式（使用少量数据）
            debug_size: 调试模式下使用的样本数
            num_workers: 数据加载的进程数

        Returns:
            train_loader, val_loader, test_loader
        """
        # 创建数据集
        train_dataset, val_dataset, test_dataset = self.create_datasets(
            tokenizer, file_path, task_type, max_length
        )

        # 调试模式
        if debug_mode:
            train_dataset = Subset(train_dataset, range(min(debug_size, len(train_dataset))))
            val_dataset = Subset(val_dataset, range(min(debug_size, len(val_dataset))))
            test_dataset = Subset(test_dataset, range(min(debug_size, len(test_dataset))))
            print(
                f"\n[调试模式] 使用数据量: 训练={len(train_dataset)}, 验证={len(val_dataset)}, 测试={len(test_dataset)}")

        # 创建 DataLoader
        train_generator = torch.Generator()
        train_generator.manual_seed(seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=train_generator
        )
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        return train_loader, val_loader, test_loader

    def get_dataset_sizes(self):
        """获取数据集大小信息"""
        if self.train_indices is None:
            self.load_indices()
        return {
            'train': len(self.train_indices),
            'val': len(self.val_indices),
            'test': len(self.test_indices)
        }


def load_data_splits(indices_dir='data_splits'):
    """
    简化的函数接口：只加载索引

    Returns:
        train_indices, val_indices, test_indices
    """
    train_idx = np.load(f'{indices_dir}/train_indices.npy')
    val_idx = np.load(f'{indices_dir}/val_indices.npy')
    test_idx = np.load(f'{indices_dir}/test_indices.npy')

    print(f"加载数据划分: 训练集={len(train_idx)}, 验证集={len(val_idx)}, 测试集={len(test_idx)}")
    return train_idx, val_idx, test_idx

# 定义绘制预测分数散点图的函数
def plot_predictions_scatter(model, test_loader, device):
    model.eval()
    true_labels = []
    predictions = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids, attention_mask, token_type_ids, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            token_type_ids = token_type_ids.to(device)
            labels = labels.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            _, preds = torch.max(outputs, dim=1)

            true_labels.extend(labels.cpu().numpy())
            predictions.extend(preds.cpu().numpy())

    true_labels = np.array(true_labels)
    predictions = np.array(predictions)

    plt.figure(figsize=(10, 6))
    plt.scatter(true_labels, predictions, alpha=0.6, color='blue', edgecolors='w', s=80)
    plt.plot([min(true_labels), max(true_labels)], [min(true_labels), max(true_labels)], 'r--', lw=2)  # 参考线
    plt.xlabel('True Labels')
    plt.ylabel('Predicted Labels')
    plt.title('Predicted vs True Labels Scatter Plot')
    plt.show()

def plot_confusion_matrix(model, test_loader, device,classes, save_path='piture',title=None):
    plt.rcParams['font.family'] = 'Times New Roman'

    model.eval()
    true_labels = []
    predictions = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids, attention_mask, token_type_ids, labels = batch

            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            token_type_ids = token_type_ids.to(device)
            labels = labels.to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            _, preds = torch.max(outputs, dim=1)

            true_labels.extend(labels.cpu().numpy())
            predictions.extend(preds.cpu().numpy())

    cm = confusion_matrix(true_labels, predictions)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes,annot_kws={"size": 22, "weight": 'bold'})
    plt.xlabel('Predicted Labels', fontsize=22, weight='bold')
    plt.ylabel('True Labels', fontsize=22, weight='bold')
    plt.title(title+' '+'Confusion Matrix', fontsize=24, weight='bold')
    plt.xticks(fontsize=20, weight='bold')
    plt.yticks(fontsize=20, weight='bold')
    plt.savefig(save_path)
    plt.close()

# 定义评估函数
def evaluate_model(model, test_loader, device, return_predictions=False):
    model.eval()
    y_true = []
    y_pred = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch[0].to(device)
            attention_mask = batch[1].to(device)
            token_type_ids = batch[2].to(device)
            labels = batch[3].to(device)

            outputs = model(input_ids, attention_mask, token_type_ids)
            _, predicted = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='weighted')
    recall = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    mcc =   matthews_corrcoef (y_true, y_pred)

    if return_predictions:
        return (accuracy, precision, recall, f1, mcc), (y_true, y_pred)
    return accuracy, precision, recall, f1, mcc


def save_results_to_csv(results, model_name, seed=None, results_file='results.csv'):
    # Create a DataFrame with the new results
    results_with_model = pd.DataFrame(results, columns=['accuracy', 'precision', 'recall', 'f1', 'mcc'])
    results_with_model.insert(0, 'model_name', model_name)
    if seed is not None:
        results_with_model.insert(1, 'seed', seed)

    try:
        # Check if the file exists
        if os.path.exists(results_file):
            # If the file exists, append the new results without writing headers
            results_with_model.to_csv(results_file, mode='a', header=False, index=False)
        else:
            # If the file does not exist, write the results with headers
            results_with_model.to_csv(results_file, index=False)

        print(f"Results have been saved to {results_file}")

    except PermissionError as e:
        print(f"PermissionError: {e}")
    except Exception as e:
        print(f"An error occurred: {e}")


def save_confusion_matrix_to_csv(model, dataloader, device, model_name,
                                 class_names=None, results_file='confusion_matrices.csv'):
    """
    计算并保存混淆矩阵到CSV文件

    Args:
        model: 训练好的模型
        dataloader: 测试集数据加载器
        device: 设备(cpu/cuda)
        model_name: 模型名称（用于区分不同模型）
        class_names: 类别名称列表，例如 ['negative', 'positive'] 或 ['视觉', '触觉', '味觉', '嗅觉', '听觉']
        results_file: 保存混淆矩阵的CSV文件路径
    """
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for input_ids, attention_mask, token_type_ids, labels in dataloader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            token_type_ids = token_type_ids.to(device)
            labels = labels.to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
            preds = torch.softmax(logits, dim=1).argmax(dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)

    # 准备保存的数据
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(len(cm))]

    # 创建DataFrame来存储混淆矩阵
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    cm_df.index.name = 'True_Label'
    cm_df.columns.name = 'Predicted_Label'

    # 添加模型名称和统计信息
    summary_data = {
        'model_name': [model_name],
        'num_classes': [len(cm)],
        'total_samples': [len(all_labels)],
        'correct_predictions': [np.trace(cm)],
        'accuracy': [np.trace(cm) / len(all_labels) if len(all_labels) > 0 else 0],
        'confusion_matrix_shape': [f"{len(cm)}x{len(cm)}"]
    }
    summary_df = pd.DataFrame(summary_data)

    # 保存到CSV（包含模型标识）
    try:
        # 保存混淆矩阵的详细内容
        # 将混淆矩阵转换为长格式以便存储
        cm_long = cm_df.reset_index().melt(id_vars='True_Label',
                                           var_name='Predicted_Label',
                                           value_name='Count')
        cm_long.insert(0, 'model_name', model_name)

        if os.path.exists(results_file):
            # 追加模式
            cm_long.to_csv(results_file, mode='a', header=False, index=False)
        else:
            # 新建文件
            cm_long.to_csv(results_file, index=False)

        print(f"Confusion matrix for {model_name} has been saved to {results_file}")
        print(
            f"  Total samples: {len(all_labels)}, Correct: {np.trace(cm)}, Accuracy: {np.trace(cm) / len(all_labels):.4f}")

        return cm, cm_df

    except Exception as e:
        print(f"An error occurred while saving confusion matrix: {e}")
        return None, None


def save_confusion_matrix_txt_simple(model, dataloader, device, model_name,
                                     class_names=None, txt_file='confusion_matrices.txt', seed=None, predictions=None):
    """
    简化版：保存混淆矩阵为CSV格式的文本，方便直接复制到Origin

    Args:
        model: 训练好的模型
        dataloader: 测试集数据加载器
        device: 设备
        model_name: 模型名称
        class_names: 类别名称列表
        txt_file: 保存的txt文件路径
    """
    if predictions is None:
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for input_ids, attention_mask, token_type_ids, labels in dataloader:
                logits = model(input_ids=input_ids.to(device),
                               attention_mask=attention_mask.to(device),
                               token_type_ids=token_type_ids.to(device))
                all_preds.extend(logits.argmax(dim=1).cpu().numpy())
                all_labels.extend(labels.numpy())
    else:
        all_labels, all_preds = predictions

    # 显式指定标签范围为 0 到 num_classes-1，防止漏掉某些类别导致矩阵维度变小
    num_classes = len(class_names)
    labels_range = list(range(num_classes))
    cm = confusion_matrix(all_labels, all_preds, labels=labels_range)

    # 确保 class_names 长度与矩阵匹配
    if class_names is None:
        class_names = [f'Class_{i}' for i in range(num_classes)]

    # 准备CSV格式的内容（制表符分隔，方便Origin直接粘贴）
    content = []
    content.append(f"# Confusion Matrix - {model_name}")
    if seed is not None:
        content.append(f"# Seed: {seed}")
    content.append(f"# Generated at: {pd.Timestamp.now()}")
    content.append(f"# Total samples: {len(all_labels)}, Accuracy: {np.trace(cm) / len(all_labels):.4f}")
    content.append("")

    # 表头
    header = "True\\Pred\t" + "\t".join([str(name) for name in class_names])
    content.append(header)

    # 数据行
    for i, true_name in enumerate(class_names):
        row = f"{true_name}\t" + "\t".join([str(cm[i, j]) for j in range(len(class_names))])
        content.append(row)

    content.append("")
    content.append("# Per-class accuracy:")
    for i, name in enumerate(class_names):
        class_total = np.sum(cm[i, :])
        if class_total > 0:
            acc = cm[i, i] / class_total
            content.append(f"# {name}: {acc:.4f} ({acc * 100:.2f}%)")

    # 打印到控制台
    print(f"\n{'=' * 60}")
    print(f"Confusion Matrix - {model_name}")
    print(f"{'=' * 60}")
    for line in content[:len(class_names) + 2]:  # 只打印表格部分
        print(line)
    print(f"{'=' * 60}\n")

    # 保存到txt文件
    try:
        with open(txt_file, 'a', encoding='utf-8') as f:
            for line in content:
                f.write(line + "\n")
            f.write("\n" + "=" * 60 + "\n\n")

        print(f"Confusion matrix saved to {txt_file}")

    except Exception as e:
        print(f"Error saving confusion matrix: {e}")

    return cm