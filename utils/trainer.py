import torch
from transformers import (
    BertTokenizer, BertModel,
    ElectraTokenizer, ElectraForPreTraining,
    XLNetTokenizer, XLNetModel
)
from typing import Dict, Any, Optional
import importlib
from pathlib import Path


class ModelTrainer:
    """统一的模型训练器"""

    # 模型类型到组件映射
    MODEL_COMPONENTS = {
        'bert': {
            'tokenizer': BertTokenizer,
            'base_model': BertModel,
        },
        'electra': {
            'tokenizer': ElectraTokenizer,
            'base_model': ElectraForPreTraining,
        },
        'xlnet': {
            'tokenizer': XLNetTokenizer,
            'base_model': XLNetModel,
        },
        'roberta': {
            'tokenizer': BertTokenizer,  # RoBERTa也使用BertTokenizer
            'base_model': BertModel,
        }
    }

    def __init__(self, model_config, task_config, training_config,
                 output_dir=None, nlp_model_module='nlp_model'):
        self.model_config = model_config
        self.task_config = task_config
        self.training_config = training_config
        self.nlp_model_module = nlp_model_module
        self.output_dir = Path(output_dir) if output_dir is not None else Path.cwd()
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        print(f"使用设备: {self.device}")

        self._setup_components()
        self._setup_dataloaders()
        self._setup_model()
        self._setup_optimizer()
        print(f"【调试】模型配置类名: {model_config.class_names}")
        print(f"【调试】模型配置类别数: {model_config.num_classes}")
    def _setup_components(self):
        """设置tokenizer和基础模型"""
        components = self.MODEL_COMPONENTS[self.model_config.model_type]

        # 加载tokenizer
        self.tokenizer = components['tokenizer'].from_pretrained(
            self.model_config.pretrained_path
        )

        # 加载基础模型
        base_model = components['base_model'].from_pretrained(
            self.model_config.pretrained_path
        ).to(self.device)

        # 动态导入分类器类
        nlp_module = importlib.import_module(self.nlp_model_module)
        classifier_class = getattr(nlp_module, self.model_config.classifier_class)

        # 创建分类器
        self.model = classifier_class(base_model).to(self.device)

    def _setup_dataloaders(self):
        """设置数据加载器"""
        from tool import DataSplitLoader

        data_loader = DataSplitLoader(self.training_config.indices_dir)
        self.train_loader, self.val_loader, self.test_loader = data_loader.create_dataloaders(
            tokenizer=self.tokenizer,
            file_path=self.task_config.file_path,
            task_type=self.task_config.task_type,
            batch_size=self.training_config.batch_size,
            max_length=self.training_config.max_length,
            debug_mode=self.training_config.debug_mode,
            debug_size=self.training_config.debug_size,
            num_workers=self.training_config.num_workers,
            seed=self.training_config.seed
        )

        sizes = data_loader.get_dataset_sizes()
        print(f"\n数据集大小: {sizes}")

    def _setup_model(self):
        """设置多GPU支持"""
        if torch.cuda.device_count() > 1:
            self.model = torch.nn.DataParallel(self.model)
            print(f"使用 {torch.cuda.device_count()} 个GPU")

    def _setup_optimizer(self):
        """设置优化器和损失函数"""
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay
        )
        self.criterion = torch.nn.CrossEntropyLoss()

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        total_correct = 0.0
        total_samples = 0

        for i, (input_ids, attention_mask, token_type_ids, labels) in enumerate(self.train_loader):
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)
            token_type_ids = token_type_ids.to(self.device)
            labels = labels.to(self.device)

            self.optimizer.zero_grad()
            logits = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids
            )
            loss = self.criterion(logits, labels)
            loss.backward()

            # 梯度裁剪
            if self.training_config.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.training_config.grad_clip
                )

            self.optimizer.step()

            total_loss += loss.item() * input_ids.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += labels.size(0)

            if i % 100 == 0:
                train_acc = total_correct / total_samples
                print(f"  Step {i}, Train Loss: {total_loss / total_samples:.4f}, Train Acc: {train_acc:.4f}")

        return {
            'loss': total_loss / total_samples,
            'accuracy': total_correct / total_samples
        }

    def train(self) -> list:
        """完整训练流程"""
        from tool import calculate_test_accuracy, evaluate_model, save_results_to_csv

        results = []

        for epoch in range(self.training_config.epochs):
            print(f"\nEpoch {epoch + 1}/{self.training_config.epochs}")

            # 训练
            train_metrics = self.train_epoch(epoch)

            # 评估
            test_acc = calculate_test_accuracy(self.model, self.test_loader, self.device)
            print(f"Epoch {epoch + 1}: Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.4f}, Test Acc: {test_acc:.4f}")

        # 最终评估
        (accuracy, precision, recall, f1, mcc), self.final_predictions = evaluate_model(
            self.model, self.test_loader, self.device, return_predictions=True
        )
        results.append((accuracy, precision, recall, f1, mcc))

        print(f"\nFinal Results - Accuracy: {accuracy:.4f}, Precision: {precision:.4f}, "
              f"Recall: {recall:.4f}, F1 Score: {f1:.4f}, MCC: {mcc:.4f}")

        # 保存结果
        save_results_to_csv(
            results,
            model_name=self.task_config.output_name,
            seed=self.training_config.seed,
            results_file=self.output_dir / 'results.csv'
        )

        return results

    def save_confusion_matrix(self):
        """保存混淆矩阵"""
        from tool import save_confusion_matrix_txt_simple

        save_confusion_matrix_txt_simple(
            self.model,
            self.test_loader,
            self.device,
            model_name=self.task_config.output_name,
            class_names=self.model_config.class_names,
            txt_file=self.output_dir / 'confusion_matrices.txt',
            seed=self.training_config.seed,
            predictions=getattr(self, 'final_predictions', None)
        )

    def save_model(self, model_path: str):
        """保存模型权重"""
        torch.save(self.model.state_dict(), model_path)
        print(f"模型权重已保存到 {model_path}")

