import argparse
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, List, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
RUN_SCRIPT = SCRIPT_DIR / 'run_experiments.py'
AGGREGATE_SCRIPT = SCRIPT_DIR / 'aggregate_seed_results.py'
DEFAULT_SEEDS = [42, 52, 62, 72, 82]


def run_seed_queue(gpu: str, seeds: List[int], python: str) -> List[Tuple[int, int]]:
    """Run one seed at a time on one GPU."""
    outcomes = []
    for seed in seeds:
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = gpu
        command = [python, str(RUN_SCRIPT), '--seeds', str(seed)]
        print(f'[GPU {gpu}] Starting seed {seed}', flush=True)
        completed = subprocess.run(command, cwd=SCRIPT_DIR, env=env)
        outcomes.append((seed, completed.returncode))
        if completed.returncode != 0:
            print(f'[GPU {gpu}] Seed {seed} failed with code {completed.returncode}', flush=True)
        else:
            print(f'[GPU {gpu}] Seed {seed} completed', flush=True)
    return outcomes


def distribute(seeds: List[int], gpus: List[str]) -> Dict[str, List[int]]:
    queues = {gpu: [] for gpu in gpus}
    for index, seed in enumerate(seeds):
        queues[gpus[index % len(gpus)]].append(seed)
    return queues


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run seed experiments in parallel with at most one process per GPU.'
    )
    gpu_group = parser.add_mutually_exclusive_group(required=True)
    gpu_group.add_argument(
        '--gpus', nargs='+',
        help='GPU IDs to use, for example: --gpus 0 1 2'
    )
    gpu_group.add_argument(
        '--num-gpus', type=int,
        help='Use GPU IDs from 0 through NUM_GPUS-1.'
    )
    parser.add_argument('--seeds', nargs='+', type=int, default=DEFAULT_SEEDS)
    parser.add_argument('--python', default=sys.executable, help='Python executable for workers.')
    parser.add_argument(
        '--no-aggregate', action='store_true',
        help='Do not calculate mean and standard deviation after successful runs.'
    )
    args = parser.parse_args()

    if args.num_gpus is not None:
        if args.num_gpus < 1:
            parser.error('--num-gpus must be at least 1')
        gpus = [str(index) for index in range(args.num_gpus)]
    else:
        gpus = list(dict.fromkeys(args.gpus))

    queues = distribute(args.seeds, gpus)
    print(f'GPU queues: {queues}', flush=True)
    failures = []

    with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
        futures = {
            executor.submit(run_seed_queue, gpu, queue, args.python): gpu
            for gpu, queue in queues.items() if queue
        }
        for future in as_completed(futures):
            gpu = futures[future]
            for seed, returncode in future.result():
                if returncode != 0:
                    failures.append((gpu, seed, returncode))

    if failures:
        details = ', '.join(
            f'GPU {gpu}/seed {seed}/code {code}' for gpu, seed, code in failures
        )
        raise SystemExit(f'Experiment failures: {details}')

    if not args.no_aggregate:
        subprocess.run(
            [args.python, str(AGGREGATE_SCRIPT)],
            cwd=SCRIPT_DIR,
            check=True
        )


if __name__ == '__main__':
    main()