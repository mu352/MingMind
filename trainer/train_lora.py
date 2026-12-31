"""MingMind LoRA SFT，沿用 train_full_sft.py 的训练顺序和共享工具。

单卡：python trainer/train_lora.py --from-weight checkpoints/your_sft/full_sft_model.pt
四卡：torchrun --standalone --nproc_per_node=4 trainer/train_lora.py --from-weight ...
续训：python trainer/train_lora.py --resume checkpoints/lora_identity/latest.pt
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import datasets  # noqa: F401，先于 torch 导入，兼容部分 Windows 环境
import argparse
import hashlib
import math
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler
from transformers import PreTrainedTokenizerFast

from model.model_mingmind import MingMindConfig, MingMindForCausalLM
from model.model_mingmind_lora import apply_lora, merge_lora, save_lora
from utiles.mm_datasets import SFTDataset
from trainer.trainer_utils import (
    Logger, ResumeBatchSampler, accumulation_groups, amp_context, build_optimizer,
    checkpoint_signature, create_grad_scaler, get_lr, get_model_params,
    is_main_process, load_checkpoint, log_metrics, restore_rng, save_checkpoint,
    save_run_config, setup_device, setup_seed,
)


def init_lora_model(options, device):
    """从项目权重读取模型配置，挂载 LoRA，然后只开放 A/B 参数训练。"""
    path = options.resume or options.from_weight
    payload = torch.load(path, map_location='cpu', weights_only=not bool(options.resume))
    if not isinstance(payload, dict) or not {'config', 'model'} <= payload.keys():
        raise ValueError('需要本项目包含 config/model 的模型权重')
    if options.resume and payload.get('signature', {}).get('stage') != 'lora':
        raise ValueError('--resume 只能恢复本脚本生成的 LoRA latest.pt')
    config = MingMindConfig(**payload['config'])
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(options.tokenizer_dir), local_files_only=True)
    actual = dict(vocab_size=len(tokenizer), bos_token_id=tokenizer.bos_token_id,
                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                  document_end_token_id=tokenizer.convert_tokens_to_ids('<|endoftext|>'))
    if any(getattr(config, key) != value for key, value in actual.items()):
        raise ValueError('Tokenizer 的词表大小或特殊 token ID 与模型不一致')
    token_hash = hashlib.sha256((options.tokenizer_dir / 'tokenizer.json').read_bytes()).hexdigest()
    saved_hash = payload.get('tokenizer_sha256') or payload.get('signature', {}).get('tokenizer_sha256')
    if saved_hash and saved_hash != token_hash:
        raise ValueError('Tokenizer 内容与权重记录不一致')
    model = MingMindForCausalLM(config)
    if not options.resume:
        model.load_state_dict(payload['model'], strict=True)
    del payload
    apply_lora(model, options.rank, options.target_modules)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_('.lora.' in name)
    Logger(('LoRA 续训断点：' if options.resume else 'LoRA 基座权重：') + str(path))
    return model.to(device), tokenizer


def train_epoch(epoch, loader, iters, start_batch=0, step=0):
    """逐组累积梯度，只更新 LoRA；保存时已完成整组 optimizer 更新。"""
    model.train()
    optimizer.zero_grad(set_to_none=True)
    batch, saved_batch = start_batch, -1
    for group, token_counts, total_tokens in accumulation_groups(loader, args.accumulation_steps, device):
        started = time.perf_counter()
        lr = get_lr(step, total_steps, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        loss_sum = torch.zeros((), dtype=torch.float64, device=device)

        # 1. 前向、反向；按全卡有效目标 token 数加权，最后不足一组也适用。
        for index, ((input_ids, labels), count) in enumerate(zip(group, token_counts)):
            input_ids, labels = input_ids.to(device), labels.to(device)
            sync = model.no_sync() if world > 1 and index < len(group) - 1 else nullcontext()
            with sync:
                with amp_context(device, args.dtype):
                    output = model(input_ids, attention_mask=input_ids.ne(raw_model.config.pad_token_id),
                                   labels=labels, use_cache=False)
                    loss = output.loss + output.aux_loss
                    backward_loss = loss * (count * world / total_tokens)
                scaler.scale(backward_loss).backward()
            loss_sum += loss.detach().double() * count
            del output, loss, backward_loss

        # 2. 解除缩放、裁剪、更新；只优化 requires_grad=True 的 LoRA 参数。
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(lora_params, args.grad_clip)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        batch += len(group)
        if scaler.get_scale() < old_scale:
            Logger('FP16 梯度溢出，跳过这次更新并降低缩放倍数')
            continue
        step += 1

        # 3. 记录日志，保存完整断点和独立适配器。
        if world > 1:
            dist.all_reduce(loss_sum)
        metrics = dict(epoch=epoch + 1, batch=batch, step=step,
                       train_loss=(loss_sum / total_tokens).item(), learning_rate=lr,
                       grad_norm=float(grad_norm), target_tokens=int(total_tokens.item()),
                       tokens_per_second=total_tokens.item() / (time.perf_counter() - started))
        if device.type == 'cuda':
            metrics['peak_memory_gib'] = torch.cuda.max_memory_allocated(device) / 1024**3
        log_metrics(metrics, args.output_dir, print_log=step % args.log_interval == 0 or step == total_steps)
        if step % args.save_interval == 0 or batch == iters or step == total_steps:
            next_epoch, next_batch = (epoch + 1, 0) if batch == iters else (epoch, batch)
            save_checkpoint(raw_model, optimizer, scaler, args.output_dir, signature,
                            next_epoch, next_batch, step, device)
            if is_main_process():
                save_lora(raw_model, args.output_dir / 'lora.pt')
            saved_batch = batch
        if step >= total_steps:
            break
    if batch == iters and saved_batch != batch:
        save_checkpoint(raw_model, optimizer, scaler, args.output_dir, signature, epoch + 1, 0, step, device)
    return step


def run(options):
    global args, device, world, model, raw_model, optimizer, scaler, lora_params
    global total_steps, signature
    args = options

    # ========== 1. 初始化环境、随机种子和输出目录 ==========
    device, rank, world = setup_device(args.device, args.dtype)
    setup_seed(args.seed + rank)
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and (args.output_dir / 'latest.pt').exists():
        raise FileExistsError('目录已有断点，请使用 --resume 或更换 --output-dir')

    # ========== 2. 加载基座、挂载 LoRA、冻结基座参数 ==========
    raw_model, tokenizer = init_lora_model(args, device)
    if args.seq_len > raw_model.config.max_position_embeddings:
        raise ValueError('训练长度超出模型上下文上限')
    lora_params = [parameter for parameter in raw_model.parameters() if parameter.requires_grad]

    # ========== 3. 准备 SFT 数据，使用现有模板和 assistant 标签 ==========
    if world > 1 and rank != 0:
        dist.barrier()
    train_ds = SFTDataset(str(args.data_path), tokenizer, args.seq_len,
                          add_system_ratio=args.add_system_ratio, empty_think_ratio=args.empty_think_ratio)
    if world > 1 and rank == 0:
        dist.barrier()
    if not len(train_ds):
        raise ValueError('训练集为空')
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, seed=args.seed)
    batch_sampler = BatchSampler(train_sampler, args.batch_size, drop_last=False)

    # ========== 4. 设置学习率、优化器、精度和断点校验信息 ==========
    total_steps = math.ceil(len(batch_sampler) / args.accumulation_steps) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optimizer = build_optimizer(raw_model, args.learning_rate, args.weight_decay)
    scaler = create_grad_scaler(device, args.dtype)
    signature = checkpoint_signature(args, raw_model.config, train_ds, world, total_steps)
    signature.update(stage='lora', rank=args.rank, target_modules=args.target_modules,
                     chat_template_sha256=hashlib.sha256(tokenizer.get_chat_template().encode('utf-8')).hexdigest(),
                     add_system_ratio=args.add_system_ratio, empty_think_ratio=args.empty_think_ratio,
                     num_workers=args.num_workers)

    # ========== 5. 恢复断点，包装 DDP，再恢复每张卡的随机状态 ==========
    start_epoch = start_batch = step = 0
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, raw_model, optimizer, scaler, signature)
        start_epoch, start_batch, step = checkpoint['epoch'], checkpoint['next_batch'], checkpoint['step']
    model = raw_model
    if world > 1:
        model = DistributedDataParallel(raw_model, device_ids=[device.index] if device.type == 'cuda' else None)
    if checkpoint:
        restore_rng(checkpoint['rng_states'][rank], device)
        del checkpoint
    save_run_config(args.output_dir, raw_model.config, args, tokenizer)
    params = get_model_params(raw_model)
    Logger(f"总参数 {params['total']:,} | LoRA 参数 {params['trainable']:,} | {device} | 进程数 {world}")
    Logger(f'LoRA rank {args.rank} | 目标层 {args.target_modules} | 计划更新 {total_steps} 次')

    # ========== 6. 逐轮训练，续训时跳过已完成的 batch ==========
    for epoch in range(start_epoch, args.epochs):
        if step >= total_steps:
            break
        train_sampler.set_epoch(epoch)
        skip = start_batch if epoch == start_epoch else 0
        loader = DataLoader(train_ds, batch_sampler=ResumeBatchSampler(batch_sampler, skip),
                            num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        step = train_epoch(epoch, loader, len(batch_sampler), start_batch=skip, step=step)

    # ========== 7. 导出适配器，以及现有推理脚本可直接加载的合并权重 ==========
    if is_main_process():
        save_lora(raw_model, args.output_dir / 'lora.pt')
        merge_lora(raw_model, None, args.output_dir / 'full_sft_model.pt',
                   tokenizer_sha256=signature['tokenizer_sha256'],
                   chat_template_sha256=signature['chat_template_sha256'])
    Logger('训练结束，结果保存至：' + str(args.output_dir))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-path', type=Path, default=ROOT / 'Dataset/datasets/mingmind/sft_datasets/sft_mingsi_identity.jsonl')
    p.add_argument('--tokenizer-dir', type=Path, default=ROOT / 'model/mingmind_tokenizer')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'checkpoints/lora_identity')
    p.add_argument('--from-weight', type=Path,
                   default=ROOT / 'checkpoints/sft/full_sft_model.pt',
                   help='本项目导出的基座权重；模型结构从文件读取')
    p.add_argument('--resume', type=Path, help='本脚本生成的可信 latest.pt，需使用相同训练配置')
    p.add_argument('--rank', type=int, default=16, help='LoRA 低秩矩阵的秩')
    p.add_argument('--target-modules', nargs='+', default=['q_proj', 'v_proj'], help='需要挂载 LoRA 的线性层名称')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=2, help='每张卡每次前向的样本数')
    p.add_argument('--seq-len', type=int, default=1024)
    p.add_argument('--accumulation-steps', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'), default='float16')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--add-system-ratio', type=float, default=0.0, help='身份训练默认不随机添加 system')
    p.add_argument('--empty-think-ratio', type=float, default=0.2)
    p.add_argument('--log-interval', type=int, default=10)
    p.add_argument('--save-interval', type=int, default=50, help='按成功的 optimizer 更新次数')
    p.add_argument('--max-steps', type=int, default=0, help='短程测试使用；0 为完整 epochs')
    args = p.parse_args()
    for name in ('rank', 'epochs', 'batch_size', 'seq_len', 'accumulation_steps', 'log_interval', 'save_interval'):
        if getattr(args, name) <= 0:
            p.error(name + ' 必须为正整数')
    if args.seq_len < 2 or args.max_steps < 0 or args.num_workers < 0:
        p.error('seq-len 至少为 2；max-steps 和 num-workers 不能为负')
    if (args.learning_rate <= 0 or args.weight_decay < 0 or args.grad_clip <= 0 or
            not 0 <= args.warmup_ratio < 1 or not 0 <= args.add_system_ratio <= 1 or
            not 0 <= args.empty_think_ratio <= 1):
        p.error('学习率、权重衰减、裁剪阈值或概率参数无效')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
