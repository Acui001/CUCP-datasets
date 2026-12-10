"""Run independent CUCP model/seed jobs on multiple visible GPUs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
from run_experiments import EXPERIMENTS
MODELS = tuple(exp['model'].name for exp in EXPERIMENTS)


def main():
    parser = argparse.ArgumentParser(description='Run CUCP jobs across GPUs.')
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 52, 62, 72, 82])
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--jobs-per-gpu', type=int, default=2)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'results_parallel')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    csv_path = args.csv.expanduser().resolve()
    if not csv_path.is_file():
        parser.error('CSV file not found: {}'.format(csv_path))
    if args.jobs_per_gpu < 1 or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error('GPU IDs must be distinct nonnegative integers; jobs-per-gpu must be positive')
    if not args.dry_run:
        import torch
        available = torch.cuda.device_count()
        if max(args.gpus) >= available:
            parser.error('Requested GPU ID exceeds visible GPU count: {}'.format(available))
    output_root = args.output_root.expanduser().resolve()
    jobs = [(seed, model) for seed in args.seeds for model in MODELS]
    slots = [gpu for gpu in args.gpus for _ in range(args.jobs_per_gpu)]
    print('Jobs: {}, GPUs: {}, slots: {}, output: {}'.format(len(jobs), args.gpus, len(slots), output_root), flush=True)
    if args.dry_run:
        for i, (seed, model) in enumerate(jobs):
            print('seed={} model={} gpu={} output={}'.format(seed, model, slots[i % len(slots)], output_root / ('seed_' + str(seed)) / model))
        return 0
    running = {}
    failed = []
    pending = iter(jobs)
    exhausted = False
    while not exhausted or running:
        for slot, gpu in enumerate(slots):
            if slot in running or exhausted:
                continue
            try:
                seed, model = next(pending)
            except StopIteration:
                exhausted = True
                break
            job_root = output_root / ('seed_' + str(seed)) / model
            job_root.mkdir(parents=True, exist_ok=True)
            log = (job_root / 'train.log').open('w', encoding='utf-8')
            env = os.environ.copy()
            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
            env['CUDA_LAUNCH_BLOCKING'] = '0'
            cmd = [sys.executable, '-u', str(ROOT / 'utils' / 'run_experiments.py'),
                   '--csv', str(csv_path), '--seeds', str(seed), '--experiment', model,
                   '--output-root', str(job_root)]
            try:
                process = subprocess.Popen(cmd, cwd=str(ROOT), env=env,
                                           stdout=log, stderr=subprocess.STDOUT)
            except Exception:
                log.close()
                raise
            running[slot] = (process, log, seed, model, gpu)
            print('START seed={} model={} gpu={} pid={}'.format(seed, model, gpu, process.pid), flush=True)
        for slot, (process, log, seed, model, gpu) in list(running.items()):
            code = process.poll()
            if code is None:
                continue
            log.close()
            del running[slot]
            print('DONE seed={} model={} gpu={} exit={}'.format(seed, model, gpu, code), flush=True)
            if code:
                failed.append((seed, model, code))
        if running:
            time.sleep(2)
    print('Failed jobs: {}'.format(failed), flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())



