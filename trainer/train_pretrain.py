"""MingMind 预训练，按 MiniMind 示例的顺序组织，便于逐段阅读。

单卡：python trainer/train_pretrain.py
四卡：torchrun --standalone --nproc_per_node=4 trainer/train_pretrain.py
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datasets  # noqa: F401，先于 torch 导入，兼容部分 Windows 环境
import argparse
import math
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Subset

from utiles.mm_datasets import PretrainDataset
from trainer.trainer_utils import (
    Logger, ResumeBatchSampler, accumulation_groups, amp_context, build_optimizer,
    checkpoint_signature, create_grad_scaler, evaluate_loss, get_lr, get_model_params,
    init_model, load_checkpoint, log_metrics, restore_rng, save_checkpoint, save_model,
    save_run_config, setup_device, setup_seed,
)


def train_epoch(epoch, loader, iters, start_batch=0, step=0):
    """训练一轮，返回累计成功更新次数。共享对象由下方 run() 初始化，与原示例一致。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch = start_batch
    saved_batch = -1

    # 一组包含若干微批次：逐个前向/反向，整组完成后更新一次权重。
    for group, token_counts, total_tokens in accumulation_groups(loader, args.accumulation_steps, device):
        started = time.perf_counter()
        lr = get_lr(step, total_steps, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)

        # 1. 前向传播、计算 loss、反向传播
        for index, ((input_ids, labels), count) in enumerate(zip(group, token_counts)):
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            sync = model.no_sync() if world > 1 and index < len(group) - 1 else nullcontext()
            with sync:  # 多卡累积时，仅最后一个微批次同步梯度
                with amp_context(device, args.dtype):
                    attention_mask = input_ids.ne(raw_model.config.pad_token_id)
                    output = model(input_ids, attention_mask=attention_mask, labels=labels, use_cache=False)
                    loss = output.loss + output.aux_loss
                    # 按有效目标数加权；padding 和最后不足一组的情况也能正确处理。
                    backward_loss = loss * (count * world / total_tokens)
                scaler.scale(backward_loss).backward()
            loss_sum += loss.detach().double() * count
            del output, loss, backward_loss

        # 2. 解除缩放 → 裁剪梯度 → 更新权重 → 清空梯度
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        batch += len(group)
        if scaler.get_scale() < old_scale:
            Logger("FP16 梯度溢出，跳过这次更新并降低缩放倍数")
            continue
        step += 1

        # 3. 记录 loss、学习率、速度和显存；有验证集时定期评估
        if world > 1:
            dist.all_reduce(loss_sum)
        metrics = {"epoch": epoch + 1, "batch": batch, "step": step,
                   "train_loss": (loss_sum / total_tokens).item(), "learning_rate": lr,
                   "grad_norm": float(grad_norm), "target_tokens": int(total_tokens.item()),
                   "tokens_per_second": total_tokens.item() / (time.perf_counter() - started)}
        if device.type == "cuda":
            metrics["peak_memory_gib"] = torch.cuda.max_memory_allocated(device) / 1024**3
        if val_loader is not None and (step % args.eval_interval == 0 or step == total_steps):
            metrics.update(evaluate_loss(model, val_loader, device, args.dtype, args.eval_batches))
        log_metrics(metrics, args.output_dir, print_log=step % args.log_interval == 0 or step == total_steps)

        # 4. 保存完整续训断点；所有卡都调用，由工具函数只让主进程写文件
        if step % args.save_interval == 0 or batch == iters or step == total_steps:
            next_epoch, next_batch = (epoch + 1, 0) if batch == iters else (epoch, batch)
            save_checkpoint(raw_model, optimizer, scaler, args.output_dir, signature,
                            next_epoch, next_batch, step, device)
            saved_batch = batch
        if step >= total_steps:
            break

    # 最后一组若因 FP16 溢出被跳过，仍记录已经消费的数据位置。
    if batch == iters and saved_batch != batch:
        save_checkpoint(raw_model, optimizer, scaler, args.output_dir, signature, epoch + 1, 0, step, device)
    return step


def run(options):
    # 沿用原示例的共享变量写法，让 train_epoch 专注于训练步骤。
    global args, device, rank, world, model, raw_model, optimizer, scaler
    global total_steps, signature, val_loader
    args = options

    # ========== 1. 初始化环境、随机种子和输出目录 ==========
    device, rank, world = setup_device(args.device, args.dtype)
    setup_seed(args.seed + rank)
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.output_dir / "latest.pt").exists():
        raise FileExistsError("目录已有断点，请使用 --resume 或更换 --output-dir")

    # ========== 2. 加载 Tokenizer，创建我们自己的 MingMind 模型 ==========
    raw_model, tokenizer = init_model(args.tokenizer_dir, device, args.model_config)
    if args.seq_len > raw_model.config.max_position_embeddings:
        raise ValueError("训练长度超出模型上下文上限")

    # ========== 3. 准备训练集和可选验证集 ==========
    if world > 1 and rank != 0:
        dist.barrier()  # 主进程先建立数据缓存，其余进程随后读取
    train_ds = PretrainDataset(str(args.data_path), tokenizer, args.seq_len)
    val_ds = PretrainDataset(str(args.val_data_path), tokenizer, args.seq_len) if args.val_data_path else None
    if world > 1 and rank == 0:
        dist.barrier()
    if not len(train_ds) or (val_ds is not None and not len(val_ds)):
        raise ValueError("训练集或验证集为空")
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, seed=args.seed)
    batch_sampler = BatchSampler(train_sampler, args.batch_size, drop_last=False)
    val_loader = None
    if val_ds is not None:
        # 验证集不复制补齐；允许每卡的验证样本数不同。
        val_subset = Subset(val_ds, range(rank, len(val_ds), world))
        val_loader = DataLoader(val_subset, batch_size=args.batch_size, num_workers=args.num_workers,
                                pin_memory=device.type == "cuda")

    # ========== 4. 设置学习率日程、优化器和混合精度 ==========
    total_steps = math.ceil(len(batch_sampler) / args.accumulation_steps) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optimizer = build_optimizer(raw_model, args.learning_rate, args.weight_decay)
    scaler = create_grad_scaler(device, args.dtype)
    signature = checkpoint_signature(args, raw_model.config, train_ds, world, total_steps)

    # ========== 5. 如果指定断点，恢复模型、优化器和训练位置 ==========
    start_epoch = start_batch = step = 0
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, raw_model, optimizer, scaler, signature)
        start_epoch, start_batch, step = checkpoint["epoch"], checkpoint["next_batch"], checkpoint["step"]

    # ========== 6. 包装 DDP，然后恢复每张卡的随机状态 ==========
    model = raw_model
    if world > 1:
        model = DistributedDataParallel(raw_model, device_ids=[device.index] if device.type == "cuda" else None)
    if checkpoint:
        restore_rng(checkpoint["rng_states"][rank], device)
        del checkpoint
    save_run_config(args.output_dir, raw_model.config, args, tokenizer)
    Logger(f"模型参数 {get_model_params(raw_model)['total']:,} | {device} | 进程数 {world}")
    Logger(f"训练长度 {args.seq_len} | 每卡 batch {args.batch_size} | 梯度累积 {args.accumulation_steps}")
    Logger("已启用独立验证集" if val_loader is not None else "未指定验证集，仅记录训练 loss")

    # ========== 7. 逐轮训练，续训时跳过已完成的 batch ==========
    for epoch in range(start_epoch, args.epochs):
        if step >= total_steps:
            break
        train_sampler.set_epoch(epoch)
        skip = start_batch if epoch == start_epoch else 0
        loader = DataLoader(train_ds, batch_sampler=ResumeBatchSampler(batch_sampler, skip),
                            num_workers=args.num_workers, pin_memory=device.type == "cuda",
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        step = train_epoch(epoch, loader, len(batch_sampler), start_batch=skip, step=step)

    # ========== 8. 导出权重；完整续训状态保存在 latest.pt ==========
    save_model(raw_model, args.output_dir / "pretrain_model.pt", tokenizer_sha256=signature["tokenizer_sha256"])
    Logger("训练结束，结果保存至：" + str(args.output_dir))
    val_loader = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-path", type=Path, default=ROOT / "Dataset/datasets/mingmind/pre_mingmind_datasets.jsonl")
    p.add_argument("--val-data-path", type=Path, help="可选：独立验证集，不能使用训练集本身")
    p.add_argument("--tokenizer-dir", type=Path, default=ROOT / "model/mingmind_tokenizer")
    p.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints/pretrain")
    p.add_argument("--model-config", type=Path, help="可选：MingMindConfig 参数 JSON，词表与标记 ID 自动校验")
    p.add_argument("--resume", type=Path, help="本脚本生成的完整 latest.pt，不是纯权重文件")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8, help="每张卡每次前向的样本数")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--accumulation-steps", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-ratio", type=float, default=0.03)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--save-interval", type=int, default=50, help="按实际成功的 optimizer 更新次数")
    p.add_argument("--eval-interval", type=int, default=500)
    p.add_argument("--eval-batches", type=int, default=50, help="每个 rank 最多评估的 batch 数")
    p.add_argument("--max-steps", type=int, default=0, help="限制成功更新总数；0 为完整 epochs，可用于短程测试")
    args = p.parse_args()
    for name in ("epochs", "batch_size", "seq_len", "accumulation_steps", "log_interval",
                 "save_interval", "eval_interval", "eval_batches"):
        if getattr(args, name) <= 0:
            p.error(name + " 必须为正整数")
    if args.seq_len < 2 or args.max_steps < 0 or args.num_workers < 0:
        p.error("seq-len 至少为 2；max-steps 和 num-workers 不能为负")
    if (not 0 <= args.warmup_ratio < 1 or args.learning_rate <= 0 or
            args.weight_decay < 0 or args.grad_clip <= 0):
        p.error("学习率、权重衰减、warmup-ratio 或 grad-clip 无效")
    if args.val_data_path and args.val_data_path.resolve() == args.data_path.resolve():
        p.error("验证集不能与训练集是同一个文件")
    return args



if __name__ == "__main__":
    try:
        run(parse_args())
    finally:
        # ========== 9. 清理分布式进程 ==========
        if dist.is_initialized():
            dist.destroy_process_group()
