"""A small distributed GPT trainer. torchrun --standalone --nproc_per_node=8 train.py ..."""
import argparse
from contextlib import nullcontext
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attn_out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 4 * width, bias=False)
        self.down = nn.Linear(4 * width, width, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(F.rms_norm(x, (d,))).reshape(b, t, 3, self.heads, d // self.heads).unbind(2)
        # RoPE uses the same head dimension and base at every scale.
        freq = 10000 ** (-torch.arange(0, d // self.heads, 2, device=x.device).float() / (d // self.heads))
        theta = torch.arange(t, device=x.device).float()[:, None] * freq[None, :]
        cos, sin = theta.cos()[None, :, None, :], theta.sin()[None, :, None, :]
        def rotary(z):
            a, b = z.float().chunk(2, dim=-1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).to(z.dtype)
        q, k = rotary(F.rms_norm(q, (q.shape[-1],))), rotary(F.rms_norm(k, (k.shape[-1],)))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True)
        x = x + self.attn_out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.down(F.relu(self.up(F.rms_norm(x, (d,)))).square())


class GPT(nn.Module):
    def __init__(self, vocab, width, layers, head_dim=128):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, width // head_dim) for _ in range(layers))
        self.head = nn.Linear(width, vocab, bias=False)
        for p in self.parameters():
            nn.init.normal_(p, std=0.5 / math.sqrt(width))
        for block in self.blocks:
            block.attn_out.weight.data.mul_(1 / math.sqrt(2 * layers))
            block.down.weight.data.mul_(1 / math.sqrt(2 * layers))

    def forward(self, x, y):
        x = F.rms_norm(self.embed(x), (self.embed.embedding_dim,))
        for block in self.blocks:
            x = block(x)
        logits = self.head(F.rms_norm(x, (x.shape[-1],)))
        return F.cross_entropy(logits.float().flatten(0, 1), y.flatten())


def zeropower_via_newtonschulz5(gradient, steps=5):
    """Moonlight's bfloat16 quintic iteration, with the smaller Gram matrix."""
    if gradient.ndim != 2:
        raise ValueError('Muon requires matrix parameters')
    x = gradient.bfloat16()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        a = x @ x.T
        b = -4.7750 * a + 2.0315 * a @ a
        x = 3.4445 * x + b @ x
    return x.T if transposed else x


class Muon(torch.optim.Optimizer):
    """Moonlight matrix update; DDP has already averaged the full gradients."""
    def __init__(self, params, lr=0.001, weight_decay=0.0, momentum=0.95, nesterov=True):
        params = list(params)
        if not math.isfinite(lr) or lr < 0 or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError('Invalid Muon learning rate or weight decay')
        if any(p.ndim != 2 for p in params):
            raise ValueError('Muon requires matrix parameters')
        if not 0 <= momentum < 1:
            raise ValueError('Invalid Muon momentum')
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=momentum,
                                     nesterov=nesterov, ns_steps=5))

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise RuntimeError('Muon does not support sparse gradients')
                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(p)
                buffer = state['momentum_buffer']
                buffer.mul_(group['momentum']).add_(p.grad)
                gradient = p.grad.add(buffer, alpha=group['momentum']) if group['nesterov'] else buffer
                update = zeropower_via_newtonschulz5(gradient, group['ns_steps'])
                # Only the orthogonalized update is shape-scaled, not weight decay.
                p.mul_(1 - group['lr'] * group['weight_decay'])
                p.add_(update, alpha=-group['lr'] * 0.2 * math.sqrt(max(p.shape)))
        return loss


def corrected_decay(optimizer, args, kwargs):
    """Defazio (2025), Algorithm 1. Both base updates already multiply WD by lr."""
    for group in optimizer.param_groups:
        if 'peak_weight_decay' in group:
            group['weight_decay'] = group['peak_weight_decay'] * (group['lr'] / group['peak_lr'])


def build_optimizers(model, lr, optimizer='muon', beta2=0.95, eps=1e-8, weight_decay=0.0,
                     *, adamw_beta1=None, muon_momentum=0.95, muon_nesterov=True,
                     adam_weight_decay=None):
    """MuonC pairs Moonlight block updates with AdamC on the remaining parameters."""
    if optimizer not in ('muon', 'adamw', 'muonc', 'adamc'):
        raise ValueError(f'Unsupported optimizer: {optimizer}')
    use_muon = optimizer in ('muon', 'muonc')
    corrected = optimizer in ('muonc', 'adamc')
    if corrected and (not math.isfinite(lr) or lr <= 0):
        raise ValueError('Corrected decay requires a positive peak LR')
    if adam_weight_decay is not None and (optimizer != 'muonc' or not math.isfinite(adam_weight_decay)
                                           or adam_weight_decay < 0):
        raise ValueError('Separate Adam decay requires MuonC and a finite nonnegative value')
    if adamw_beta1 is None:
        adamw_beta1 = 0.95 if use_muon else 0.9
    matrices = [p for p in model.blocks.parameters() if p.requires_grad and p.ndim == 2] if use_muon else []
    matrix_ids = {id(p) for p in matrices}
    others = [p for p in model.parameters() if p.requires_grad and id(p) not in matrix_ids]
    optimizers = []
    if matrices:
        muon = Muon(matrices, lr=lr, weight_decay=weight_decay, momentum=muon_momentum, nesterov=muon_nesterov)
        if corrected:
            muon.param_groups[0].update(peak_lr=lr, peak_weight_decay=weight_decay)
        optimizers.append(muon)
    if others:
        # GPT normalizes the embedding output. The final vocabulary projection
        # is unnormalized and keeps ordinary decoupled decay (paper, section 6).
        adam_decay = weight_decay if adam_weight_decay is None else adam_weight_decay
        groups = [dict(params=others)]
        if corrected:
            groups = [dict(params=[p for p in others if p is not model.head.weight],
                           peak_lr=lr, peak_weight_decay=adam_decay),
                      dict(params=[p for p in others if p is model.head.weight])]
        optimizers.append(torch.optim.AdamW(
            groups, lr=lr, betas=(adamw_beta1, beta2), eps=eps,
            weight_decay=adam_decay,
            fused=all(p.is_cuda for p in others)))
    if corrected:
        for opt in optimizers:
            opt.register_step_pre_hook(corrected_decay)
    return optimizers


class TokenStream:
    """Consume disjoint global batches, including shard boundaries, without repeating data."""
    def __init__(self, pattern, batch_tokens, seq_len, rank, world, offset=0):
        from glob import glob
        self.paths = [Path(p) for p in sorted(glob(pattern))]
        if not self.paths:
            raise ValueError(f"No token shards match {pattern}")
        self.batch_tokens, self.seq_len = batch_tokens, seq_len
        self.rank, self.world = rank, world
        self.index, self.pos = 0, 0
        self.tokens = self.load(self.paths[0])
        while offset >= len(self.tokens):
            offset -= len(self.tokens)
            self.index += 1
            if self.index == len(self.paths):
                raise ValueError('Token offset is beyond the dataset')
            self.tokens = self.load(self.paths[self.index])
        self.pos = offset

    @staticmethod
    def load(path):
        header = np.fromfile(path, dtype='<i4', count=256)
        if len(header) != 256 or tuple(header[:2]) != (20240520, 1):
            raise ValueError(f"Invalid nanoGPT shard: {path}")
        count = int(header[2])
        if count <= 0 or path.stat().st_size != 1024 + 2 * count:
            raise ValueError(f"Incorrect shard length: {path}")
        return np.memmap(path, mode='r', dtype='<u2', offset=1024, shape=(count,))

    def next(self, device):
        # One lookahead token is retained for the next batch. Rank offsets never overlap inputs.
        needed = self.batch_tokens + 1
        pieces = []
        while needed:
            take = min(needed, len(self.tokens) - self.pos)
            pieces.append(np.array(self.tokens[self.pos:self.pos + take], dtype=np.int64))
            self.pos += take
            needed -= take
            if needed:
                self.index += 1
                if self.index == len(self.paths):
                    raise RuntimeError("Training data exhausted; provide more unique tokens")
                self.tokens = self.load(self.paths[self.index])
                self.pos = 0
        self.pos -= 1
        buf = np.concatenate(pieces)
        local = self.batch_tokens // self.world
        start = self.rank * local
        buf = torch.from_numpy(buf[start:start + local + 1]).to(device)
        return buf[:-1].reshape(-1, self.seq_len), buf[1:].reshape(-1, self.seq_len)


def train_partition(batch, microbatch, rank, world):
    """Keep all DDP ranks; zero-weight duplicate work below one sequence per rank."""
    if min(batch, microbatch, world) <= 0 or not 0 <= rank < world:
        raise ValueError('Invalid training partition')
    active = min(world, batch // microbatch)
    if not active or batch % (active * microbatch) or world % active:
        raise ValueError('Batch must divide into microbatches and active ranks must divide world size')
    return rank % active, active, batch // (active * microbatch), world / active if rank < active else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='data/fineweb100B/fineweb_train_*.bin')
    parser.add_argument('--val', default='data/fineweb100B/fineweb_val_*.bin')
    parser.add_argument('--width', type=int, default=512)
    parser.add_argument('--layers', type=int, default=6)
    parser.add_argument('--head-dim', type=int, default=128)
    parser.add_argument('--vocab', type=int, default=50304)
    parser.add_argument('--seq-len', type=int, default=4096)
    parser.add_argument('--batch-sequences', type=int, default=128)
    parser.add_argument('--microbatch', type=int, default=1)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--optimizer', choices=('muon', 'adamw', 'muonc', 'adamc'), default='muon')
    parser.add_argument('--beta2', type=float, default=0.95)
    parser.add_argument('--adamw-beta1', type=float)
    parser.add_argument('--muon-momentum', type=float, default=0.95)
    parser.add_argument('--muon-nesterov', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--eps', type=float, default=1e-8)
    parser.add_argument('--weight-decay', type=float, default=0.0)
    parser.add_argument('--adam-weight-decay', type=float, help='MuonC Adam group coefficient (defaults to --weight-decay)')
    parser.add_argument('--warmup-fraction', type=float, default=0.01)
    parser.add_argument('--min-lr-ratio', type=float, default=0.05)
    parser.add_argument('--val-batches', type=int, default=16)
    parser.add_argument('--val-offset', type=int, default=0)
    parser.add_argument('--eval-every', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--compile', action='store_true')
    hardware = parser.add_mutually_exclusive_group()
    hardware.add_argument('--require-h800', action='store_true')
    hardware.add_argument('--require-gpu', choices=('H800', 'H200'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.adamw_beta1 is None:
        args.adamw_beta1 = 0.95 if args.optimizer in ('muon', 'muonc') else 0.9
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    if min(args.width, args.layers, args.head_dim, args.steps, args.seq_len, args.microbatch, args.val_batches, args.eval_every) <= 0:
        raise ValueError('Sizes, steps and evaluation counts must be positive')
    if args.width % args.head_dim or args.head_dim % 2:
        raise ValueError('Width must divide into even-sized attention heads')
    data_rank, data_world, accum, gradient_scale = train_partition(args.batch_sequences, args.microbatch, rank, world)
    if (any(not math.isfinite(v) for v in (args.lr, args.beta2, args.eps, args.weight_decay,
                                         args.warmup_fraction, args.min_lr_ratio))
            or args.lr <= 0 or not 0 < args.beta2 < 1 or args.eps <= 0 or not 0 <= args.warmup_fraction < 1
            or not 0 <= args.adamw_beta1 < 1 or not 0 <= args.muon_momentum < 1):
        raise ValueError('Invalid optimizer configuration')
    if args.val_offset < 0 or not 0 <= args.min_lr_ratio <= 1 or args.weight_decay < 0:
        raise ValueError('Invalid data offset or schedule')
    if args.out.exists():
        raise ValueError(f'Refusing to overwrite existing run: {args.out}')
    device = torch.device('cuda', local_rank)
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', timeout=timedelta(minutes=10), device_id=device)
    gpu = torch.cuda.get_device_name(device)
    required_gpu = 'H800' if args.require_h800 else args.require_gpu
    if required_gpu and (required_gpu not in gpu or world != 8):
        raise RuntimeError(f'Expected 8× {required_gpu}, got world_size={world}, {gpu}')
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('high')
    model = GPT(args.vocab, args.width, args.layers, args.head_dim).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    active_parameters = sum(p.numel() for p in model.blocks.parameters())
    source_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config = vars(args) | dict(world_size=world, gpu=gpu, node=socket.gethostname(), parameters=parameters,
                              active_parameters=active_parameters, torch=torch.__version__, cuda=torch.version.cuda,
                              source_sha256=source_sha, status='running',
                              active_train_ranks=data_world, duplicate_compute_factor=world / data_world)
    if args.optimizer in ('muon', 'muonc'):
        config.update(muon_ns_steps=5,
                      muon_ns_eps=1e-7, muon_lr_scale='0.2 * sqrt(max(rows, cols))',
                      muon_parameters='2D transformer block parameters; fused QKV stays one matrix',
                      adamw_lr_ratio=1.0)
    if args.optimizer in ('muonc', 'adamc'):
        config.update(corrected_decay='lr / peak_lr', output_decay='adamw')
    if rank == 0:
        args.out.mkdir(parents=True)
        (args.out / 'config.json').write_text(json.dumps(config, default=str, indent=2) + '\n')
        (args.out / 'train.py').write_bytes(Path(__file__).read_bytes())
    optimizers = build_optimizers(model, args.lr, args.optimizer, args.beta2, args.eps, args.weight_decay,
                                  adamw_beta1=args.adamw_beta1, muon_momentum=args.muon_momentum,
                                  muon_nesterov=args.muon_nesterov, adam_weight_decay=args.adam_weight_decay)
    wrapped = DDP(model, device_ids=[local_rank])
    if args.compile:
        wrapped = torch.compile(wrapped)
    train = TokenStream(args.train, args.batch_sequences * args.seq_len, args.seq_len, data_rank, data_world)
    training_time = 0.0
    step_times = []

    def emit(record):
        if rank == 0:
            line = json.dumps(record, allow_nan=False)
            print(line, flush=True)
            with (args.out / 'metrics.jsonl').open('a') as f:
                f.write(line + '\n')

    def evaluate(step):
        wrapped.eval()
        validation = TokenStream(args.val, world * args.microbatch * args.seq_len, args.seq_len, rank, world,
                                 offset=args.val_offset)
        loss = torch.zeros((), device=device)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for _ in range(args.val_batches):
                x, y = validation.next(device)
                loss += wrapped(x, y).detach()
        dist.all_reduce(loss)
        loss /= world * args.val_batches
        if not torch.isfinite(loss):
            raise RuntimeError(f'Nonfinite validation loss at step {step}')
        result = dict(step=step, val_loss=loss.item(), tokens=step * args.batch_sequences * args.seq_len,
                      train_seconds=training_time)
        emit(result)
        wrapped.train()
        return result

    emit(dict(event='startup', world_size=world, gpu=gpu, node=socket.gethostname(), parameters=parameters,
              active_parameters=active_parameters, source_sha256=source_sha))
    initial = evaluate(0)
    warmup = max(1, round(args.steps * args.warmup_fraction)) if args.warmup_fraction else 0
    for step in range(args.steps):
        dist.barrier()
        torch.cuda.synchronize()
        start_time = time.perf_counter()
        x, y = train.next(device)
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device)
        for i in range(accum):
            sync = wrapped.no_sync() if i < accum - 1 else nullcontext()
            with sync:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = wrapped(x[i * args.microbatch:(i + 1) * args.microbatch],
                                   y[i * args.microbatch:(i + 1) * args.microbatch]) / accum
                    if data_world != world:
                        loss = loss * gradient_scale
                loss.backward()
            loss_sum += loss.detach()
        dist.all_reduce(loss_sum)
        loss_sum /= world
        if not torch.isfinite(loss_sum):
            raise RuntimeError(f'Nonfinite loss at step {step + 1}')
        fraction = (step + 1) / warmup if step < warmup else 1 - (1 - args.min_lr_ratio) * (step - warmup) / max(1, args.steps - warmup - 1)
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group['lr'] = args.lr * fraction
            optimizer.step()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start_time
        elapsed_max = torch.tensor(elapsed, device=device)
        dist.all_reduce(elapsed_max, op=dist.ReduceOp.MAX)
        elapsed = elapsed_max.item()
        training_time += elapsed
        step_times.append(elapsed)
        emit(dict(step=step + 1, train_loss=loss_sum.item(), lr=args.lr * fraction,
                  step_seconds=elapsed, train_seconds=training_time,
                  tokens=(step + 1) * args.batch_sequences * args.seq_len))
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            final = evaluate(step + 1)
    # Analytical model matmul FLOPs + causal attention QK/AV; excludes optimizer and rematerialization.
    per_token_flops = 6 * (active_parameters + args.vocab * args.width) + 6 * args.layers * args.seq_len * args.width
    summary = config | final | dict(status='complete', initial_val_loss=initial['val_loss'],
        training_flops=per_token_flops * final['tokens'], flops_per_token=per_token_flops,
        steady_step_seconds=float(np.median(step_times[min(5, len(step_times) - 1):])),
        peak_memory_bytes=torch.cuda.max_memory_allocated(), timing_includes_data_and_optimizer=True)
    if rank == 0:
        (args.out / 'summary.json').write_text(json.dumps(summary, default=str, indent=2) + '\n')
    emit(dict(event='complete', steps=args.steps, val_loss=final['val_loss'], train_seconds=training_time))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
