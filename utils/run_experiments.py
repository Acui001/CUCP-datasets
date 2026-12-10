import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ModelConfig, TaskConfig, TrainingConfig
from trainer import ModelTrainer
from tool import set_seed
MODEL_ROOT = PROJECT_ROOT / 'model'
RESULTS_ROOT = PROJECT_ROOT / 'results'
SEEDS = [42, 52, 62, 72, 82]

# ========== 定义所有实验配置 ==========
EXPERIMENTS = [
    # Bert情感分析
    {
        'model': ModelConfig(
            name='bert-sentiment',
            model_type='bert',
            pretrained_path=str(MODEL_ROOT / 'bert-base-chinese'),
            classifier_class='Bert_SentimentClassifier',
            num_classes=2,
            class_names=['negative', 'positive']
        ),
        'task': TaskConfig(
            task_type='sentiment',
            output_name='bert-sentiment'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=None
        ),
        'save_path': 'CUCP_bert_sentiment_with_negative.pth'
    },

    # Bert感官分析
    {
        'model': ModelConfig(
            name='bert-sensory',
            model_type='bert',
            pretrained_path=str(MODEL_ROOT / 'bert-base-chinese'),
            classifier_class='Bert_SensoryClassifier',
            num_classes=6,
            class_names=['视觉', '触觉', '味觉', '嗅觉', '听觉','服务']
        ),
        'task': TaskConfig(
            task_type='sensory',
            output_name='bert-sensory'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=1.0
        ),
        'save_path': 'CUCP_bert_sensory_with_negative.pth'
    },

    # ELECTRA情感分析
    {
        'model': ModelConfig(
            name='electra-sentiment',
            model_type='electra',
            pretrained_path=str(MODEL_ROOT / 'chinese-electra-base-discriminator'),
            classifier_class='Electra_SentimentClassifier',
            num_classes=2,
            class_names=['negative', 'positive']
        ),
        'task': TaskConfig(
            task_type='sentiment',
            output_name='electra_sentiment'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=0.5
        ),
        'save_path': 'CUCP_electra_sentiment_with_negative.pth'
    },

    # ELECTRA感官分析
    {
        'model': ModelConfig(
            name='electra-sensory',
            model_type='electra',
            pretrained_path=str(MODEL_ROOT / 'chinese-electra-base-discriminator'),
            classifier_class='Electra_SensoryClassifier',
            num_classes=6,
            class_names=['视觉', '触觉', '味觉', '嗅觉', '听觉','服务']
        ),
        'task': TaskConfig(
            task_type='sensory',
            output_name='electra_sensory'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=1.0
        ),
        'save_path': 'CUCP_electra_sensory_with_negative.pth'
    },

    # RoBERTa情感分析
    {
        'model': ModelConfig(
            name='roberta-sentiment',
            model_type='roberta',
            pretrained_path=str(MODEL_ROOT / 'chinese-roberta-wwm-ext'),
            classifier_class='Roberta_SentimentClassifier',
            num_classes=2,
            class_names=['negative', 'positive']
        ),
        'task': TaskConfig(
            task_type='sentiment',
            output_name='Robert_sentiment'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=None
        ),
        'save_path': 'CUCP_Robert_sentiment_with_negative.pth'
    },

    # RoBERTa感官分析
    {
        'model': ModelConfig(
            name='roberta-sensory',
            model_type='roberta',
            pretrained_path=str(MODEL_ROOT / 'chinese-roberta-wwm-ext'),
            classifier_class='Bert_SensoryClassifier',
            num_classes=6,
            class_names=['视觉', '触觉', '味觉', '嗅觉', '听觉','服务']
        ),
        'task': TaskConfig(
            task_type='sensory',
            output_name='Robert_sensory'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=None
        ),
        'save_path': 'CUCP_Robert_sensory_with_negative.pth'
    },

    # XLNet情感分析
    {
        'model': ModelConfig(
            name='xlnet-sentiment',
            model_type='xlnet',
            pretrained_path=str(MODEL_ROOT / 'chinese-xlnet-base'),
            classifier_class='XLnet_SentimentClassifier',
            num_classes=2,
            class_names=['negative', 'positive']
        ),
        'task': TaskConfig(
            task_type='sentiment',
            output_name='xlnet_sentiment'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=None
        ),
        'save_path': 'CUCP_xlnet_sentiment_with_negative.pth'
    },

    # XLNet感官分析
    {
        'model': ModelConfig(
            name='xlnet-sensory',
            model_type='xlnet',
            pretrained_path=str(MODEL_ROOT / 'chinese-xlnet-base'),
            classifier_class='XLnet_SensoryClassifier',
            num_classes=6,
            class_names=['视觉', '触觉', '味觉', '嗅觉', '听觉','服务']
        ),
        'task': TaskConfig(
            task_type='sensory',
            output_name='xlnet_sensory'
        ),
        'training': TrainingConfig(
            batch_size=64,
            grad_clip=None
        ),
        'save_path': 'CUCP_xlnet_sensory_with_negative.pth'
    }
]


# ========== 运行所有实验 ==========

def run_all_experiments(seeds=None):
    """Run every configured experiment once for each requested seed."""
    seeds = SEEDS if seeds is None else list(seeds)

    for seed in seeds:
        print(f"\n{'#' * 60}")
        print(f"Random seed: {seed}")
        print(f"{'#' * 60}")

        for i, exp_config in enumerate(EXPERIMENTS):
            exp_config['training'].seed = seed
            set_seed(seed)

            task_name = exp_config['task'].task_type
            output_dir = RESULTS_ROOT / f'seed_{seed}' / task_name

            print(f"\n{'=' * 60}")
            print(
                f"Experiment {i + 1}/{len(EXPERIMENTS)}: "
                f"{exp_config['model'].name} (seed={seed})"
            )
            print(f"Output directory: {output_dir}")
            print(f"{'=' * 60}\n")

            trainer = ModelTrainer(
                model_config=exp_config['model'],
                task_config=exp_config['task'],
                training_config=exp_config['training'],
                output_dir=output_dir
            )

            trainer.train()
            trainer.save_confusion_matrix()
            trainer.save_model(output_dir / f"{exp_config['model'].name}.pth")

            print(f"\nExperiment {exp_config['model'].name} completed.\n")


def run_single_experiment(experiment_name: str, seed: int = 42):
    """Run one named experiment with a reproducible seed."""
    for exp_config in EXPERIMENTS:
        if exp_config['model'].name == experiment_name:
            exp_config['training'].seed = seed
            set_seed(seed)

            output_dir = RESULTS_ROOT / f'seed_{seed}' / exp_config['task'].task_type
            trainer = ModelTrainer(
                model_config=exp_config['model'],
                task_config=exp_config['task'],
                training_config=exp_config['training'],
                output_dir=output_dir
            )
            trainer.train()
            trainer.save_confusion_matrix()
            trainer.save_model(output_dir / f"{exp_config['model'].name}.pth")
            return
    print(f"Experiment not found: {experiment_name}")


if __name__ == '__main__':
    import argparse
    import os

    parser = argparse.ArgumentParser(description='Run reproducible NLP experiments.')
    parser.add_argument('--csv', type=Path, help='Input CSV file path (UTF-8 or GBK).')
    parser.add_argument('--output-root', type=Path, help='Output root; defaults to results.')
    parser.add_argument(
        '--seeds', nargs='+', type=int, default=SEEDS,
        help='One or more random seeds. Defaults to the five study seeds.'
    )
    parser.add_argument(
        '--experiment', choices=[exp['model'].name for exp in EXPERIMENTS],
        help='Run only one experiment instead of all eight experiments.'
    )
    parser.add_argument(
        '--smoke-test', action='store_true',
        help=(
            'Run one epoch on 16 samples. Tests all experiments by default and writes '
            'only under results/smoke_test.'
        )
    )
    args = parser.parse_args()
    if args.csv:
        csv_path = args.csv.expanduser().resolve()
        if not csv_path.is_file():
            parser.error(f'CSV file not found: {csv_path}')
        for exp_config in EXPERIMENTS:
            exp_config['task'].file_path = str(csv_path)
        print(f'Input CSV: {csv_path}')

    if args.output_root:
        RESULTS_ROOT = args.output_root.expanduser().resolve()
    os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '0')

    if args.smoke_test:
        smoke_seed = args.seeds[0]
        RESULTS_ROOT = PROJECT_ROOT / 'results' / 'smoke_test'
        smoke_experiments = (
            [args.experiment]
            if args.experiment
            else [exp['model'].name for exp in EXPERIMENTS]
        )
        for exp_config in EXPERIMENTS:
            if exp_config['model'].name in smoke_experiments:
                exp_config['training'].epochs = 1
                exp_config['training'].debug_mode = True
                exp_config['training'].debug_size = 16
                exp_config['training'].batch_size = 8
        for smoke_experiment in smoke_experiments:
            run_single_experiment(smoke_experiment, seed=smoke_seed)
    elif args.experiment:
        for requested_seed in args.seeds:
            run_single_experiment(args.experiment, seed=requested_seed)
    else:
        run_all_experiments(args.seeds)