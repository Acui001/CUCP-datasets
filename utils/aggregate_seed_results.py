import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / 'results'
METRICS = ['accuracy', 'precision', 'recall', 'f1', 'mcc']


def load_task_results(results_root: Path, task: str) -> pd.DataFrame:
    frames = []
    for csv_path in sorted(results_root.glob(f'seed_*/{task}/results.csv')):
        frame = pd.read_csv(csv_path)
        if 'seed' not in frame.columns:
            try:
                seed_dir_name = csv_path.parents[1].name
                frame['seed'] = int(seed_dir_name[len('seed_'):])
            except ValueError as exc:
                raise ValueError(f'Cannot determine seed from {csv_path}') from exc
        frame['source_file'] = str(csv_path)
        frames.append(frame)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    missing = {'model_name', 'seed', *METRICS} - set(combined.columns)
    if missing:
        raise ValueError(f'Missing columns for {task}: {sorted(missing)}')

    # Reruns append rows; retain the latest result for each model/seed pair.
    return combined.drop_duplicates(['model_name', 'seed'], keep='last')


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    grouped = frame.groupby('model_name', sort=True)[METRICS]
    means = grouped.mean().add_suffix('_mean')
    stds = grouped.std(ddof=1).add_suffix('_std')
    counts = grouped.size().rename('num_seeds')
    summary = pd.concat([counts, means, stds], axis=1).reset_index()

    for metric in METRICS:
        summary[f'{metric}_mean_std'] = summary.apply(
            lambda row: (
                f"{row[f'{metric}_mean']:.6f} ± {row[f'{metric}_std']:.6f}"
                if pd.notna(row[f'{metric}_std'])
                else f"{row[f'{metric}_mean']:.6f} ± NA"
            ),
            axis=1
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Calculate mean and sample standard deviation across seed results.'
    )
    parser.add_argument('--results-root', type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        '--tasks', nargs='+', choices=['sentiment', 'sensory'],
        default=['sentiment', 'sensory']
    )
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()

    results_root = args.results_root.resolve()
    output_dir = (args.output_dir or results_root / 'summary').resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_summaries = []

    for task in args.tasks:
        frame = load_task_results(results_root, task)
        if frame.empty:
            print(f'No seed results found for task: {task}')
            continue

        raw_path = output_dir / f'{task}_all_seeds.csv'
        summary_path = output_dir / f'{task}_mean_std.csv'
        frame.to_csv(raw_path, index=False, encoding='utf-8-sig')
        task_summary = summarize(frame)
        task_summary.insert(0, 'task', task)
        task_summary.to_csv(summary_path, index=False, encoding='utf-8-sig')
        all_summaries.append(task_summary)
        print(f'Saved: {summary_path}')

    if all_summaries:
        combined_path = output_dir / 'all_tasks_mean_std.csv'
        pd.concat(all_summaries, ignore_index=True).to_csv(
            combined_path, index=False, encoding='utf-8-sig'
        )
        print(f'Saved: {combined_path}')


if __name__ == '__main__':
    main()