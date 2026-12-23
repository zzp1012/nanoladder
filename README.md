# Nano Scaling Ladder

Train the same five GPT models with Muon, MuonW or MuonC on
[FineWeb100B](https://huggingface.co/datasets/kjj0/fineweb100B-gpt2).
Fit a loss curve on four widths and predict the fifth at **11.90×** the
training compute of d1280.

## Reproduce the result on CPU

From the repository root, use Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install numpy==1.26.4
python -m research.fit_loss
```

The script reads the [45 measured validation losses](results/reference.json)
in seed order 10, 11, 12. It averages each triple, fits
`log(NLL − 1.2)` against log training FLOPs on d512 through d1280, and
checks the d2048 prediction against the value frozen before training it.

| Recipe | d2048 prediction | d2048 mean NLL | Absolute error |
| --- | ---: | ---: | ---: |
| Muon | 2.678457 | 2.680395 | 0.001938 |
| MuonW | 2.647659 | 2.657119 | 0.009460 |
| MuonC | 2.637751 | 2.647909 | 0.010158 |

All losses are in nats. MuonC had the lowest mean NLL at each width.
Its 0.010158 error was accepted after review as close to 0.01. It exceeded
the original strict threshold.

## Train one model

Use one Linux node with eight BF16-capable NVIDIA GPUs. The portable
[environment](requirements.txt) uses PyTorch 2.7.1. The example below
installs its CUDA 12.6 build in the environment from the CPU example.

```bash
uv pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python scripts/ladder.py muonc --rung d512 --seed 10 --dry-run
python scripts/ladder.py muonc --rung d512 --prepare
python scripts/ladder.py muonc --rung d512 --seed 10
```

The dry run prints the full distributed command. Preparation downloads and
verifies four training shards and one validation shard (1 GB total).
Training writes the configuration, metrics and final `summary.json` to
`runs/muonc/d512-s10/`. Use a fresh output root with `--out` to repeat a run.

## Train a full ladder

Omit `--seed` for all three seeds and `--rung` for all five widths. The
following example uses a separate output root so it can follow the single
run above. Each recipe launches **15 sequential eight-GPU runs**.

```bash
python scripts/ladder.py muonc --prepare
for recipe in muon muonw muonc; do
    python scripts/ladder.py "$recipe" --out runs/full
    python -m research.fit_loss --runs runs/full --recipe "$recipe"
done
```

All recipes share the same 202 training shards and one validation shard
(40.6 GB total). Use `--data-dir` for a different cache during preparation
and training. The launcher verifies the required prefix against
[SHA-256 checksums](data/SHA256SUMS) before each invocation.

## Configurations

Each file specifies the model, training budget, global batch, optimizer
steps and peak LR for all three recipes. The last three columns show mean
validation NLL.

| Rung | Layers | Tokens per seed | Muon | MuonW | MuonC |
| --- | ---: | ---: | ---: | ---: | ---: |
| [d512](configs/d512.json) | 6 | 361,758,720 | 3.797352 | 3.782895 | 3.767011 |
| [d768](configs/d768.json) | 8 | 1,069,547,520 | 3.443524 | 3.422394 | 3.410270 |
| [d1024](configs/d1024.json) | 12 | 2,894,069,760 | 3.155446 | 3.131119 | 3.118546 |
| [d1280](configs/d1280.json) | 14 | 5,230,297,088 | 3.000480 | 2.971605 | 2.959926 |
| [d2048 holdout](configs/d2048.json) | 20 | 20,132,659,200 | 2.680395 | 2.657119 | 2.647909 |

[Shared settings](configs/common.json) use GPT-2 tokenization, 4,096-token
sequences, 1% LR warmup and linear decay to 5% of peak. Evaluation uses
256 batches starting at validation token 50,000,000. The original Muon
fitting runs used eight H800s. The other runs used eight H200s with
PyTorch 2.14.0a0+4fdf77b940.nv26.08 and CUDA 13.4. Results can vary
with hardware and software versions.

- **Muon** uses zero weight decay.
- **MuonW** uses decoupled weight decay 0.1 for Muon and AdamW.
- **MuonC** uses [corrected weight decay](https://arxiv.org/abs/2506.02285)
  with peak coefficients 0.4 for block matrices and 0.05 for AdamC.
  The output projection retains ordinary decoupled decay at 0.05.

The reference file includes the fitted batch and LR laws. For training
tokens `T`, width `d` and global batch `B` in sequences, use each law's
named exponents below. Round the batch prediction to the nearest multiple
of eight in log space that divides the token budget exactly, then evaluate LR.

```text
B  = batch0 × (T / 1e9)^tokens × (d / 768)^width
LR = lr0    × (T / 1e9)^tokens × (d / 768)^width × (B / 64)^batch
```

The rung files already contain the resolved settings. The release covers
the final training runs and loss fits. The tuning sweeps are excluded.
