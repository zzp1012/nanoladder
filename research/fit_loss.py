"""Reproduce the four-point loss fit using the reference NLLs or a completed ladder."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np

from scripts.ladder import COMMON, ROOT, RUNGS, settings

FLOOR = 1.2
FIT = ('d512', 'd768', 'd1024', 'd1280')
HOLDOUT = 'd2048'


def read_losses(out, recipe, rung):
    losses = []
    for seed in COMMON['seeds']:
        path = out / recipe / f'{rung}-s{seed}' / 'summary.json'
        run = json.loads(path.read_text())
        expected = settings(recipe, rung, seed) | dict(
            status='complete', step=RUNGS[rung][recipe]['steps'], tokens=RUNGS[rung]['tokens'],
            world_size=COMMON['world_size'], training_flops=RUNGS[rung]['training_flops'], compile=False)
        for key, value in expected.items():
            if run.get(key) != value:
                raise ValueError(f'{path} has incorrect {key}')
        losses.append(run['val_loss'])
    return losses


def fit(losses):
    compute = np.array([RUNGS[r]['training_flops'] for r in FIT], dtype=float)
    y = np.array([mean(losses[r]) for r in FIT])
    ref = np.exp(np.mean(np.log(compute)))
    design = np.column_stack([np.ones(len(FIT)), np.log(compute / ref)])
    intercept, exponent = np.linalg.lstsq(design, np.log(y - FLOOR), rcond=None)[0]
    scale = np.exp(intercept)
    prediction = FLOOR + scale * (RUNGS[HOLDOUT]['training_flops'] / ref) ** exponent
    return scale, exponent, ref, prediction


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recipe', choices=COMMON['recipes'], help='Default: all three recipes')
    parser.add_argument('--runs', type=Path, help='Read training summaries under this output root')
    args = parser.parse_args()
    reference = json.loads((ROOT / 'results/reference.json').read_text())
    print('Input:', args.runs or 'published three-seed NLLs')
    for name in [args.recipe] if args.recipe else COMMON['recipes']:
        losses = (reference[name]['nll'] if args.runs is None else
                  {r: read_losses(args.runs, name, r) for r in (*FIT, HOLDOUT)})
        for rung in (*FIT, HOLDOUT):
            vals = np.asarray(losses[rung])
            if vals.shape != (len(COMMON['seeds']),) or not np.all(np.isfinite(vals) & (vals > FLOOR)):
                raise ValueError(f'Invalid losses for {name} {rung}')
        scale, exponent, ref, prediction = fit(losses)
        if args.runs is None and abs(prediction - reference[name]['frozen_prediction']) > 1e-10:
            raise ValueError(f'{name} fit does not reproduce the frozen prediction')
        observed = mean(losses[HOLDOUT])
        print(f'{name}   NLL = {FLOOR} + {scale:.6f} (FLOPs / {ref:.6g})^{exponent:.6f}')
        print('  ' + '   '.join(f'{r} {mean(losses[r]):.6f}' for r in (*FIT, HOLDOUT)))
        print(f'  d2048 prediction {prediction:.6f}   observed {observed:.6f}   '
              f'absolute error {abs(prediction-observed):.6f}')


if __name__ == '__main__':
    main()
