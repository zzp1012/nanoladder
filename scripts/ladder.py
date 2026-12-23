"""Prepare data or launch one recipe on a single eight-GPU node."""
import argparse
from glob import escape
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
COMMON = json.loads((ROOT / 'configs/common.json').read_text())
RUNGS = {p.stem: json.loads(p.read_text()) for p in sorted(
    (ROOT / 'configs').glob('d*.json'), key=lambda p: int(p.stem[1:]))}
SOURCE = 'https://huggingface.co/datasets/kjj0/fineweb100B-gpt2/resolve/50d1422b27e1a928440c26a8829f3f827f44ac56'
SHARD_TOKENS = 100_000_000
VAL = 'fineweb_val_000000.bin'


def prepare(root, tokens, download):
    # Include the final lookahead token used by next-token prediction.
    count = tokens // SHARD_TOKENS + 1
    names = [f'fineweb_train_{i:06d}.bin' for i in range(1, count + 1)]
    hashes = {name: digest for digest, name in
              (line.split() for line in (ROOT / 'data/SHA256SUMS').read_text().splitlines())}
    if download:
        root.mkdir(parents=True, exist_ok=True)
    print(f"Checking {count} training shards and one validation shard in {root}", flush=True)
    for name in [VAL, *names]:
        path = root / name
        expected = hashes[name]
        if path.exists():
            with path.open('rb') as f:
                if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                    raise ValueError(f'Checksum mismatch in {path}')
        elif download:
            print(f'Downloading {name}', flush=True)
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                part = Path(tmp) / name
                with urllib.request.urlopen(f'{SOURCE}/{name}?download=true', timeout=120) as src:
                    with part.open('wb') as dst:
                        shutil.copyfileobj(src, dst, 1024 * 1024)
                with part.open('rb') as f:
                    if hashlib.file_digest(f, 'sha256').hexdigest() != expected:
                        raise ValueError(f'Download checksum mismatch for {name}')
                part.replace(path)
        else:
            raise FileNotFoundError(f'{path} missing. Run the same command with --prepare first.')
    # The trainer sorts the glob. A stray earlier shard would shift every example.
    if sorted(p.name for p in root.glob('fineweb_train_*.bin'))[:count] != names:
        raise ValueError('Unexpected training shard in the selected prefix')
    print(f'Verified {count} training shards and one validation shard.', flush=True)


def settings(recipe, rung, seed):
    cfg = RUNGS[rung]
    args = COMMON['training'] | COMMON['recipes'][recipe] | cfg[recipe]
    if args['steps'] * args['batch_sequences'] * args['seq_len'] != cfg['tokens']:
        raise ValueError(f'Incorrect token budget for {recipe} {rung}')
    return args | dict(width=cfg['width'], layers=cfg['layers'], seed=seed, eval_every=args['steps'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', choices=COMMON['recipes'])
    parser.add_argument('--rung', choices=RUNGS, help='Default: all five widths')
    parser.add_argument('--seed', type=int, choices=COMMON['seeds'], help='Default: all three seeds')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/fineweb100B')
    parser.add_argument('--out', type=Path, default=ROOT / 'runs')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--prepare', action='store_true', help='Download and verify only the required shards, then exit')
    mode.add_argument('--dry-run', action='store_true', help='Print commands without reading data or starting training')
    args = parser.parse_args()
    rungs = [args.rung] if args.rung else list(RUNGS)
    seeds = [args.seed] if args.seed is not None else COMMON['seeds']
    data = args.data_dir.resolve()
    budget = max(RUNGS[r]['tokens'] for r in rungs)
    if args.prepare:
        prepare(data, budget, download=True)
        return

    commands = []
    for rung in rungs:
        for seed in seeds:
            out = args.out.resolve() / args.recipe / f'{rung}-s{seed}'
            if out.exists() and not args.dry_run:
                parser.error(f'{out} already exists. Choose a new --out directory.')
            cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
                   f"--nproc_per_node={COMMON['world_size']}", str(ROOT / 'train.py'),
                   '--train', escape(str(data)) + '/fineweb_train_*.bin',
                   '--val', escape(str(data / VAL)), '--out', str(out)]
            for key, value in settings(args.recipe, rung, seed).items():
                flag = key.replace('_', '-')
                if isinstance(value, bool):
                    cmd.append(('--' if value else '--no-') + flag)
                else:
                    cmd.extend(['--' + flag, str(value)])
            commands.append(cmd)

    if not args.dry_run:
        import torch
        if torch.cuda.device_count() < COMMON['world_size']:
            parser.error('Training requires eight visible CUDA GPUs on one node.')
        prepare(data, budget, download=False)
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    for cmd in commands:
        print(shlex.join(cmd), flush=True)
        if not args.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
