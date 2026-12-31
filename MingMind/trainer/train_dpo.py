"""MingMind DPO：使用冻结的初始策略作参考，以偏好对更新语言模型。"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datasets  # noqa: F401，先于 torch 导入，兼容 Windows 环境
import argparse
import hashlib
import math
import time
from contextlib import nullcontext
from itertools import islice

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Subset

from utiles.mm_datasets import DPODataset
from utiles.reward_format import validate_reward_lengths
from trainer.trainer_utils import (
    Logger, ResumeBatchSampler, amp_context, build_optimizer, checkpoint_signature,
    file_sha256, init_rl_policy,
    create_grad_scaler, get_lr, get_model_params, load_checkpoint, log_metrics, restore_rng,
    save_checkpoint, save_model, save_run_config, setup_device, setup_seed, unwrap_model,
)


def sequence_logps(logits, labels):
    """只累加最后回答的 next-token logprob，历史与 padding 标记为 -100。"""
    token_nll = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), labels[:, 1:],
                               ignore_index=-100, reduction='none')
    return -token_nll.sum(dim=1)


def dpo_loss(policy_logps, reference_logps, beta):
    """chosen/rejected 的隐式奖励为 beta * (log pi - log pi_ref)。"""
    if (policy_logps.ndim != 1 or policy_logps.shape != reference_logps.shape
            or not policy_logps.numel() or policy_logps.numel() % 2):
        raise ValueError('策略与参考分数必须是同形状的一维成对张量')
    chosen, rejected = (beta * (policy_logps - reference_logps)).chunk(2)
    return -F.logsigmoid(chosen - rejected).mean(), chosen.detach(), rejected.detach()


def pair_accumulation_groups(loader, accumulation_steps, device):
    """按实际偏好对数加权，处理不足一个累积组的尾批次。"""
    iterator = iter(loader)
    while group := list(islice(iterator, accumulation_steps)):
        counts = [batch['input_ids'].shape[0] // 2 for batch in group]
        total = torch.tensor(sum(counts), dtype=torch.float64, device=device)
        if dist.is_initialized():
            dist.all_reduce(total)
        yield group, counts, total


def batch_dpo(policy, batch, include_aux=True):
    ids = batch['input_ids'].to(device, non_blocking=True)
    mask = batch['attention_mask'].to(device, non_blocking=True)
    labels = batch['labels'].to(device, non_blocking=True)
    with torch.no_grad(), amp_context(device, args.dtype):
        ref_output = reference(ids, attention_mask=mask)
        ref_logps = sequence_logps(ref_output.logits, labels)
        del ref_output
    with amp_context(device, args.dtype):
        output = policy(ids, attention_mask=mask)
        preference_loss, chosen, rejected = dpo_loss(sequence_logps(output.logits, labels), ref_logps, args.beta)
        loss = preference_loss + output.aux_loss if include_aux else preference_loss
    stats = torch.stack([loss.detach(), chosen.gt(rejected).float().mean(),
                         (chosen - rejected).mean(), chosen.mean(), rejected.mean()])
    return loss, stats


@torch.no_grad()
def evaluate_dpo(policy, loader, max_batches):
    raw = unwrap_model(policy)
    was_training = raw.training
    raw.eval()
    totals = torch.zeros(4, dtype=torch.float64, device=device)
    try:
        for batch in islice(loader, max_batches):
            _, stats = batch_dpo(raw, batch, include_aux=False)
            count = batch['input_ids'].shape[0] // 2
            totals[:3] += stats[:3].double() * count
            totals[3] += count
        if dist.is_initialized():
            dist.all_reduce(totals)
        if not totals[3].item():
            raise ValueError('验证集没有有效偏好对')
        loss, accuracy, margin = (totals[:3] / totals[3]).tolist()
        return {'val_loss': loss, 'val_accuracy': accuracy, 'val_margin': margin}
    finally:
        raw.train(was_training)


def train_epoch(epoch, loader, iters, start_batch=0, step=0):
    """训练一轮并返回成功更新次数；共享对象由 run() 初始化。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch, saved_batch = start_batch, -1
    for group, counts, total_pairs in pair_accumulation_groups(loader, args.accumulation_steps, device):
        started = time.perf_counter()
        lr = get_lr(step, total_steps, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        totals = torch.zeros(5, dtype=torch.float64, device=device)

        # 1. 两候选拼接前向，计算 DPO 损失，按偏好对数加权累积梯度
        for index, (micro_batch, count) in enumerate(zip(group, counts)):
            sync = model.no_sync() if world > 1 and index < len(group) - 1 else nullcontext()
            with sync:
                loss, stats = batch_dpo(model, micro_batch)
                scaler.scale(loss * (count * world / total_pairs)).backward()
            totals += stats.double() * count
            del loss, stats

        # 2. 解除缩放 → 裁剪全部可训练参数 → 更新 → 清空梯度
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        batch += len(group)
        if scaler.get_scale() < old_scale:
            Logger('FP16 梯度溢出，跳过这次更新并降低缩放倍数')
            continue
        step += 1

        # 3. 记录排序准确率、奖励间隔和验证指标
        if world > 1:
            dist.all_reduce(totals)
        loss, accuracy, margin, chosen, rejected = (totals / total_pairs).tolist()
        metrics = {'epoch': epoch + 1, 'batch': batch, 'step': step, 'train_loss': loss,
                   'reward_accuracy': accuracy, 'reward_margin': margin,
                   'chosen_reward': chosen, 'rejected_reward': rejected, 'learning_rate': lr,
                   'grad_norm': float(grad_norm), 'target_pairs': int(total_pairs.item()),
                   'pairs_per_second': total_pairs.item() / (time.perf_counter() - started)}
        if device.type == 'cuda':
            metrics['peak_memory_gib'] = torch.cuda.max_memory_allocated(device) / 1024**3
        if val_loader is not None and (step % args.eval_interval == 0 or step == total_steps):
            metrics.update(evaluate_dpo(model, val_loader, args.eval_batches))
        log_metrics(metrics, args.output_dir, print_log=step % args.log_interval == 0 or step == total_steps)

        # 4. 保存策略、优化器与各卡随机状态
        if step % args.save_interval == 0 or batch == iters or step == total_steps:
            next_epoch, next_batch = (epoch + 1, 0) if batch == iters else (epoch, batch)
            save_checkpoint(raw_model, optimizer, scaler, args.output_dir, signature,
                            next_epoch, next_batch, step, device)
            saved_batch = batch
        if step >= total_steps:
            break
    if batch == iters and saved_batch != batch:
        save_checkpoint(raw_model, optimizer, scaler, args.output_dir, signature, epoch + 1, 0, step, device)
    return step


def run(options):
    global args, device, rank, world, raw_model, model, reference, optimizer, scaler, signature, total_steps, val_loader
    args = options
    if args.from_weight.is_dir():
        args.from_weight = args.from_weight / 'full_sft_model.pt'

    # ========== 1. 初始化环境、随机种子和独立输出目录 ==========
    device, rank, world = setup_device(args.device, args.dtype)
    setup_seed(args.seed + rank)
    args.output_dir = args.output_dir.resolve()
    source_dir = args.from_weight if args.from_weight.is_dir() else args.from_weight.parent
    if args.output_dir == source_dir.resolve():
        raise ValueError('output-dir 不能覆盖 SFT 来源目录')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((args.output_dir / name).exists() for name in ['latest.pt', 'dpo_model.pt']):
        raise FileExistsError('目录已有DPO 权重，请使用 --resume 或更换 --output-dir')

    # ========== 2. 从同一 SFT 权重初始化策略和冻结参考模型 ==========
    raw_model, reference, tokenizer, template_hash = init_rl_policy(args, device)
    raw_model.to(device)
    source_hash = file_sha256(args.from_weight)

    # ========== 3. 编码成对数据，过滤完全相同或截断后相同的候选 ==========
    if world > 1 and rank != 0:
        dist.barrier()
    dataset_options = dict(max_length=args.seq_len, max_prompt_length=args.max_prompt_length)
    train_ds = DPODataset(args.data_path, tokenizer, **dataset_options)
    val_ds = None
    if args.val_data_path:
        val_ds = DPODataset(args.val_data_path, tokenizer, **dataset_options)
    if world > 1 and rank == 0:
        dist.barrier()
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, seed=args.seed)
    batch_sampler = BatchSampler(sampler, args.batch_size, drop_last=False)
    loader_options = dict(num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                          collate_fn=train_ds.collate_pairs)
    val_loader = None
    if val_ds is not None:
        val_loader = DataLoader(Subset(val_ds, range(rank, len(val_ds), world)), batch_size=args.batch_size,
                                **loader_options)

    # ========== 4. 优化器、混合精度与偏好训练签名 ==========
    total_steps = math.ceil(len(batch_sampler) / args.accumulation_steps) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optimizer = build_optimizer(raw_model, args.learning_rate, args.weight_decay)
    scaler = create_grad_scaler(device, args.dtype)
    signature = checkpoint_signature(args, raw_model.config, train_ds, world, total_steps)
    signature.update(stage='dpo', beta=args.beta, source_policy_sha256=source_hash,
                     chat_template_sha256=hashlib.sha256(tokenizer.get_chat_template().encode()).hexdigest(),
                     max_prompt_length=args.max_prompt_length, dpo_format_version=1,
                     eval_interval=args.eval_interval, eval_batches=args.eval_batches, num_workers=args.num_workers,
                     validation_fingerprint=val_ds.samples._fingerprint if val_ds is not None else None)

    # ========== 5. 恢复策略、优化器和训练位置 ==========
    start_epoch = start_batch = step = 0
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, raw_model, optimizer, scaler, signature)
        start_epoch, start_batch, step = checkpoint['epoch'], checkpoint['next_batch'], checkpoint['step']

    # ========== 6. 包装 DDP、恢复随机状态并保存配置 ==========
    model = raw_model
    if world > 1:
        model = DistributedDataParallel(raw_model, device_ids=[device.index] if device.type == 'cuda' else None)
    if checkpoint:
        restore_rng(checkpoint['rng_states'][rank], device)
        del checkpoint
    save_run_config(args.output_dir, raw_model.config, args, tokenizer)
    params = get_model_params(raw_model)
    Logger(f"DPO 模型参数 {params['total']:,}，可训练 {params['trainable']:,} | {device} | 进程数 {world}")
    Logger(f'训练偏好对 {len(train_ds):,}/{train_ds.source_length:,}，过滤相同候选 {train_ds.skipped_pairs:,} '
           f'| 每卡 batch {args.batch_size} | 按批次动态补齐')
    if val_ds is not None:
        Logger(f'验证偏好对 {len(val_ds):,}/{val_ds.source_length:,}，过滤相同候选 {val_ds.skipped_pairs:,}')

    # ========== 7. 逐轮训练，续训时跳过已经完成的 batch ==========
    for epoch in range(start_epoch, args.epochs):
        if step >= total_steps:
            break
        sampler.set_epoch(epoch)
        skip = start_batch if epoch == start_epoch else 0
        loader = DataLoader(train_ds, batch_sampler=ResumeBatchSampler(batch_sampler, skip),
                            generator=torch.Generator().manual_seed(args.seed + epoch), **loader_options)
        step = train_epoch(epoch, loader, len(batch_sampler), start_batch=skip, step=step)

    # ========== 8. 导出 DPO 对话模型，latest.pt 用于续训 ==========
    save_model(raw_model, args.output_dir / 'dpo_model.pt', stage='dpo',
               tokenizer_sha256=signature['tokenizer_sha256'], chat_template_sha256=signature['chat_template_sha256'], beta=args.beta)
    Logger('DPO 训练结束，结果保存至：' + str(args.output_dir))
    val_loader = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--from-weight', type=Path,
                   default=ROOT / 'checkpoints/sft/full_sft_model.pt',
                   help='SFT 导出的 full_sft_model.pt 或其所在目录')
    p.add_argument('--tokenizer-dir', type=Path, help='默认读取来源权重同级 tokenizer 目录')
    p.add_argument('--data-path', type=Path, default=ROOT / 'Dataset/datasets/mingmind/rl_datasets/dpo.jsonl')
    p.add_argument('--val-data-path', type=Path, help='可选：独立偏好验证集')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'checkpoints/dpo_mingmind')
    p.add_argument('--resume', type=Path, help='本脚本的 latest.pt；须提供相同的初始 SFT 权重')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=2, help='每卡偏好对数，前向时展开为两倍候选数')
    p.add_argument('--seq-len', type=int, default=1024)
    p.add_argument('--max-prompt-length', type=int, help='历史 token 预算，默认 seq-len 的一半，左右候选共享同一历史')
    p.add_argument('--accumulation-steps', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=5e-7)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'), default='float16')
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-interval', type=int, default=10)
    p.add_argument('--save-interval', type=int, default=50)
    p.add_argument('--eval-interval', type=int, default=50)
    p.add_argument('--eval-batches', type=int, default=50)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--beta', type=float, default=0.1)
    args = p.parse_args()
    if args.max_prompt_length is None:
        args.max_prompt_length = args.seq_len // 2
    for name in ('epochs', 'batch_size', 'seq_len', 'accumulation_steps', 'log_interval', 'save_interval',
                 'eval_interval', 'eval_batches'):
        if getattr(args, name) <= 0:
            p.error(name + ' 必须为正整数')
    try:
        validate_reward_lengths(args.seq_len, args.max_prompt_length)
    except ValueError as error:
        p.error(str(error))
    if args.num_workers < 0 or args.max_steps < 0:
        p.error('num-workers 和 max-steps 不能为负')
    if (not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.grad_clip)
            or args.grad_clip <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or not 0 <= args.warmup_ratio < 1):
        p.error('学习率、梯度裁剪、weight-decay 或 warmup-ratio 无效')
    if args.val_data_path and args.val_data_path.resolve() == args.data_path.resolve():
        p.error('验证集不能与训练集是同一文件')
    if not math.isfinite(args.beta) or args.beta <= 0:
        p.error('beta 必须为有限正数')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    finally:
        # ========== 9. 清理分布式进程 ==========
        if dist.is_initialized():
            dist.destroy_process_group()
