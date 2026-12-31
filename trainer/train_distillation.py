"""MingMind 白盒蒸馏，沿用 train_full_sft.py 的组织顺序和共享训练工具。

教师默认使用 251M 身份最终版，学生默认从 81M Dense 预训练权重初始化。
目标：alpha * CE + (1-alpha) * temperature**2 * KL(teacher || student) + 学生 MoE 辅助损失。
仅 assistant 内容及真实结束标记参与 CE / KL；词表必须相同，统一采用教师对话模板。

单卡：python trainer/train_distillation.py --device cuda:0
多卡：torchrun --standalone --nproc_per_node=4 trainer/train_distillation.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import datasets  # noqa: F401，先于 torch 导入，兼容部分 Windows 环境
import argparse
import hashlib
import json
import math
import time
from contextlib import nullcontext
from itertools import islice

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler, Subset

from utiles.mm_datasets import SFTDataset
from trainer.trainer_utils import (
    Logger, ResumeBatchSampler, accumulation_groups, amp_context, build_optimizer,
    checkpoint_signature, create_grad_scaler, get_lr, get_model_params, is_main_process,
    load_checkpoint, log_metrics, restore_rng, save_checkpoint, save_model,
    save_run_config, setup_device, setup_seed, unwrap_model,
)


def file_sha256(path):
    """分块计算来源哈希，不把大权重文件整体读入内存。"""
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def load_model(path, tokenizer_dir, device, resume=False):
    """按权重内的真实配置加载本项目模型，校验词表和模板。"""
    from transformers import PreTrainedTokenizerFast
    from model.model_mingmind import MingMindConfig, MingMindForCausalLM

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'找不到权重：{path}；服务器权重请在服务器运行，或显式指定本机路径')
    payload = torch.load(path, map_location='cpu', weights_only=not resume)
    if not isinstance(payload, dict) or not {'config', 'model'} <= payload.keys():
        raise ValueError('需要本项目包含 config/model 的权重文件，不兼容旧 MiniMind 裸 state_dict')
    saved = payload.get('signature', {}) if resume else payload
    if resume and saved.get('stage') != 'distillation':
        raise ValueError('--resume 只能恢复本脚本生成的蒸馏 latest.pt')
    config = MingMindConfig(**payload['config'])
    tokenizer_dir = Path(tokenizer_dir) if tokenizer_dir else path.parent / 'tokenizer'
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
    actual = dict(vocab_size=len(tokenizer), bos_token_id=tokenizer.bos_token_id,
                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                  document_end_token_id=tokenizer.convert_tokens_to_ids('<|endoftext|>'))
    if any(getattr(config, key) != value for key, value in actual.items()):
        raise ValueError('Tokenizer 的词表大小或特殊 token ID 与权重配置不一致')
    token_hash = file_sha256(tokenizer_dir / 'tokenizer.json')
    if saved.get('tokenizer_sha256') != token_hash:
        raise ValueError('权重缺少匹配的 tokenizer_sha256；请使用训练时保存的 tokenizer')
    template_hash = hashlib.sha256(tokenizer.get_chat_template().encode('utf-8')).hexdigest()
    if saved.get('chat_template_sha256') and saved['chat_template_sha256'] != template_hash:
        raise ValueError('对话模板与权重记录不一致')
    raw = MingMindForCausalLM(config)
    if not resume:
        raw.load_state_dict(payload['model'], strict=True)
    info = {'tokenizer_sha256': token_hash, 'chat_template_sha256': template_hash,
            'source_weight_sha256': saved.get('source_student_sha256') if resume else file_sha256(path),
            'source_chat_template_sha256': saved.get('source_student_chat_template_sha256', template_hash)}
    del payload
    return raw.to(device), tokenizer, info


def init_distillation_models(options, device):
    """恢复学生，冻结教师；参数量可以不同，token ID 的语义必须完全相同。"""
    student_path = options.resume or options.student_weight
    student, tokenizer, info = load_model(student_path, options.tokenizer_dir, device, bool(options.resume))
    teacher, teacher_tokenizer, teacher_info = load_model(
        options.teacher_weight, options.teacher_tokenizer_dir, device)
    if info['tokenizer_sha256'] != teacher_info['tokenizer_sha256']:
        raise ValueError('教师与学生的词表不同，不能直接对 logits 做白盒蒸馏')
    info['source_student_sha256'] = info.pop('source_weight_sha256')
    info['source_student_chat_template_sha256'] = info.pop('source_chat_template_sha256')
    if info['chat_template_sha256'] != teacher_info['chat_template_sha256']:
        # 输入只渲染一次供师生共用；学生从预训练转入对话学习时采用教师格式。
        tokenizer.chat_template = teacher_tokenizer.get_chat_template()
        info['chat_template_sha256'] = teacher_info['chat_template_sha256']
        Logger('师生词表一致；本次训练与导出统一使用教师对话模板')
    if get_model_params(student)['total'] >= get_model_params(teacher)['total']:
        raise ValueError('本脚本用于大模型蒸馏小模型，学生参数量应小于教师')
    teacher.requires_grad_(False)
    teacher.eval()
    student.requires_grad_(True)
    info.update(teacher_sha256=teacher_info['source_weight_sha256'],
                teacher_config=teacher.config.to_dict())
    Logger('学生续训断点：' + str(student_path) if options.resume else '学生初始化权重：' + str(student_path))
    Logger('冻结教师权重：' + str(options.teacher_weight))
    del teacher_tokenizer
    return student, teacher, tokenizer, info


def distillation_loss(student_logits, teacher_logits, temperature=1.5):
    """有效 token 上的 T² * KL(teacher || student)，在 FP32 下计算概率。"""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature 必须为有限正数')
    if student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape:
        raise ValueError('蒸馏 logits 必须是同形状的 [有效 token 数, 词表大小]')
    if not student_logits.shape[0]:
        return student_logits.float().sum() * 0
    with torch.no_grad():
        teacher_log_probs = F.log_softmax(teacher_logits.float() / temperature, dim=-1)
    student_log_probs = F.log_softmax(student_logits.float() / temperature, dim=-1)
    return F.kl_div(student_log_probs, teacher_log_probs, reduction='batchmean',
                    log_target=True) * temperature**2


def batch_losses(student, teacher, input_ids, labels, options):
    """前向一次；移位与 SFT 一致，只选择 assistant 的真实目标位置。"""
    mask = input_ids.ne(unwrap_model(student).config.pad_token_id)
    with amp_context(input_ids.device, options.dtype):
        output = student(input_ids, attention_mask=mask, use_cache=False)
        if options.alpha < 1:
            with torch.no_grad():
                teacher_output = teacher(input_ids, attention_mask=mask, use_cache=False)
    targets = labels[:, 1:]
    valid = targets.ne(-100)
    student_logits = output.logits[:, :-1, :][valid].float()
    if valid.any():
        ce_loss = F.cross_entropy(student_logits, targets[valid])
    else:
        ce_loss = student_logits.sum() * 0
    if options.alpha < 1:
        teacher_logits = teacher_output.logits[:, :-1, :][valid]
        kd_loss = distillation_loss(student_logits, teacher_logits, options.temperature)
    else:
        kd_loss = student_logits.sum() * 0
    aux_loss = output.aux_loss
    loss = options.alpha * ce_loss + (1 - options.alpha) * kd_loss + aux_loss
    return loss, ce_loss, kd_loss, aux_loss


@torch.no_grad()
def evaluate_distillation(student, teacher, loader, device, options):
    """验证 CE 和 KL，按有效 token 汇总；验证损失不包含学生 MoE 辅助项。"""
    raw = unwrap_model(student)
    was_training = raw.training
    raw.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    try:
        for ids, labels in islice(loader, options.eval_batches):
            ids, labels = ids.to(device), labels.to(device)
            count = labels[:, 1:].ne(-100).sum()
            _, ce, kd, _ = batch_losses(raw, teacher, ids, labels, options)
            totals[0] += ce.double() * count
            totals[1] += kd.double() * count
            totals[2] += count
        if dist.is_initialized():
            dist.all_reduce(totals)
        if not totals[2].item():
            raise ValueError('验证集没有可计算的目标 token')
        ce, kd = (totals[:2] / totals[2]).tolist()
        return {'val_loss': ce, 'perplexity': math.exp(min(ce, 80)), 'val_distill_loss': kd,
                'val_total_loss': options.alpha * ce + (1 - options.alpha) * kd}
    finally:
        raw.train(was_training)


def train_epoch(epoch, loader, iters, start_batch=0, step=0):
    """训练一轮，返回累计成功更新次数；教师始终冻结，只有学生反向传播。"""
    model.train()
    teacher_model.eval()
    optimizer.zero_grad(set_to_none=True)
    batch, saved_batch = start_batch, -1
    for group, token_counts, total_tokens in accumulation_groups(loader, args.accumulation_steps, device):
        started = time.perf_counter()
        lr = get_lr(step, total_steps, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        loss_sums = torch.zeros(4, dtype=torch.float64, device=device)

        # 1. 学生前向、教师软目标、损失计算和梯度累积
        for index, ((input_ids, labels), count) in enumerate(zip(group, token_counts)):
            input_ids = input_ids.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            sync = model.no_sync() if world > 1 and index < len(group) - 1 else nullcontext()
            with sync:
                losses = batch_losses(model, teacher_model, input_ids, labels, args)
                backward_loss = losses[0] * (count * world / total_tokens)
                scaler.scale(backward_loss).backward()
            loss_sums += torch.stack([loss.detach().double() for loss in losses]) * count
            del losses, backward_loss

        # 2. 解除缩放 → 裁剪学生梯度 → 更新 → 清空梯度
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

        # 3. 分别记录 CE、KL、学生辅助损失；有独立验证集时定期评估
        if world > 1:
            dist.all_reduce(loss_sums)
        loss, ce, kd, aux = (loss_sums / total_tokens).tolist()
        metrics = {'epoch': epoch + 1, 'batch': batch, 'step': step, 'train_loss': loss,
                   'ce_loss': ce, 'distill_loss': kd, 'aux_loss': aux, 'learning_rate': lr,
                   'grad_norm': float(grad_norm), 'target_tokens': int(total_tokens.item()),
                   'tokens_per_second': total_tokens.item() / (time.perf_counter() - started)}
        if device.type == 'cuda':
            metrics['peak_memory_gib'] = torch.cuda.max_memory_allocated(device) / 1024**3
        if val_loader is not None and (step % args.eval_interval == 0 or step == total_steps):
            metrics.update(evaluate_distillation(model, teacher_model, val_loader, device, args))
        log_metrics(metrics, args.output_dir, print_log=step % args.log_interval == 0 or step == total_steps)

        # 4. 保存学生及优化器、随机状态；教师仅记录来源，不写入学生断点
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
    # 与其他训练脚本保持一致，共享对象在 run() 中初始化。
    global args, device, rank, world, model, raw_model, teacher_model, optimizer, scaler
    global total_steps, signature, val_loader
    args = options

    # ========== 1. 初始化环境、随机种子和独立输出目录 ==========
    device, rank, world = setup_device(args.device, args.dtype)
    setup_seed(args.seed + rank)
    args.output_dir = args.output_dir.resolve()
    source_dirs = {args.teacher_weight.resolve().parent, args.student_weight.resolve().parent}
    if args.output_dir in source_dirs:
        raise ValueError('output-dir 不能覆盖教师或学生的来源目录')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any((args.output_dir / name).exists() for name in ['latest.pt', 'distillation_model.pt']):
        raise FileExistsError('目录已有蒸馏权重，请使用 --resume 或更换 --output-dir')

    # ========== 2. 加载师生真实配置，校验词表，冻结教师 ==========
    if args.tokenizer_dir is None:
        args.tokenizer_dir = (args.resume or args.student_weight).parent / 'tokenizer'
    if args.teacher_tokenizer_dir is None:
        args.teacher_tokenizer_dir = args.teacher_weight.parent / 'tokenizer'
    raw_model, teacher_model, tokenizer, source_info = init_distillation_models(args, device)
    if args.seq_len > min(raw_model.config.max_position_embeddings, teacher_model.config.max_position_embeddings):
        raise ValueError('训练长度超出教师或学生的上下文上限')

    # ========== 3. 准备训练集和可选独立验证集 ==========
    if world > 1 and rank != 0:
        dist.barrier()
    train_ds = SFTDataset(str(args.data_path), tokenizer, args.seq_len,
                          add_system_ratio=args.add_system_ratio, empty_think_ratio=args.empty_think_ratio)
    val_ds = SFTDataset(str(args.val_data_path), tokenizer, args.seq_len,
                        add_system_ratio=0.0, empty_think_ratio=1.0) if args.val_data_path else None
    if world > 1 and rank == 0:
        dist.barrier()
    if not len(train_ds) or (val_ds is not None and not len(val_ds)):
        raise ValueError('训练集或验证集为空')
    train_sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank, seed=args.seed)
    batch_sampler = BatchSampler(train_sampler, args.batch_size, drop_last=False)
    val_loader = None
    if val_ds is not None:
        val_subset = Subset(val_ds, range(rank, len(val_ds), world))
        val_loader = DataLoader(val_subset, batch_size=args.batch_size, num_workers=args.num_workers,
                                pin_memory=device.type == 'cuda')

    # ========== 4. 学生优化器、混合精度和可复现的蒸馏签名 ==========
    total_steps = math.ceil(len(batch_sampler) / args.accumulation_steps) * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    optimizer = build_optimizer(raw_model, args.learning_rate, args.weight_decay)
    scaler = create_grad_scaler(device, args.dtype)
    signature = checkpoint_signature(args, raw_model.config, train_ds, world, total_steps)
    signature.update(source_info, stage='distillation', alpha=args.alpha, temperature=args.temperature,
                     add_system_ratio=args.add_system_ratio, empty_think_ratio=args.empty_think_ratio,
                     num_workers=args.num_workers, eval_interval=args.eval_interval, eval_batches=args.eval_batches,
                     validation_fingerprint=val_ds.samples._fingerprint if val_ds is not None else None)

    # ========== 5. 恢复学生模型、优化器、缩放器与数据位置 ==========
    start_epoch = start_batch = step = 0
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, raw_model, optimizer, scaler, signature)
        start_epoch, start_batch, step = checkpoint['epoch'], checkpoint['next_batch'], checkpoint['step']

    # ========== 6. 仅包装学生 DDP，随后恢复各卡随机状态 ==========
    model = raw_model
    if world > 1:
        model = DistributedDataParallel(raw_model, device_ids=[device.index] if device.type == 'cuda' else None)
    if checkpoint:
        restore_rng(checkpoint['rng_states'][rank], device)
        del checkpoint
    save_run_config(args.output_dir, raw_model.config, args, tokenizer)
    if is_main_process():
        (args.output_dir / 'distillation_config.json').write_text(
            json.dumps(signature, ensure_ascii=False, indent=2), encoding='utf-8')
    Logger(f"教师参数 {get_model_params(teacher_model)['total']:,}（冻结） | 学生参数 {get_model_params(raw_model)['total']:,}")
    Logger(f'训练长度 {args.seq_len} | 每卡 batch {args.batch_size} | 梯度累积 {args.accumulation_steps} | 进程数 {world}')
    Logger(f'总损失 = {args.alpha} * CE + {1 - args.alpha:g} * T^2*KL + 学生辅助损失；T={args.temperature}')

    # ========== 7. 逐轮蒸馏，续训时跳过已经消费的 batch ==========
    for epoch in range(start_epoch, args.epochs):
        if step >= total_steps:
            break
        train_sampler.set_epoch(epoch)
        skip = start_batch if epoch == start_epoch else 0
        loader = DataLoader(train_ds, batch_sampler=ResumeBatchSampler(batch_sampler, skip),
                            num_workers=args.num_workers, pin_memory=device.type == 'cuda',
                            generator=torch.Generator().manual_seed(args.seed + epoch))
        step = train_epoch(epoch, loader, len(batch_sampler), start_batch=skip, step=step)

    # ========== 8. 导出学生权重，教师来源保存在配置与断点签名中 ==========
    save_model(raw_model, args.output_dir / 'distillation_model.pt', stage='distillation',
               tokenizer_sha256=signature['tokenizer_sha256'],
               chat_template_sha256=signature['chat_template_sha256'])
    Logger('蒸馏结束，学生权重保存至：' + str(args.output_dir))
    val_loader = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--teacher-weight', type=Path, default=ROOT / 'checkpoints/teacher/full_sft_model.pt')
    p.add_argument('--student-weight', type=Path, default=ROOT / 'checkpoints/pretrain/pretrain_model.pt')
    p.add_argument('--tokenizer-dir', type=Path, help='学生 tokenizer，默认使用学生权重同级的 tokenizer 目录')
    p.add_argument('--teacher-tokenizer-dir', type=Path, help='教师 tokenizer，默认使用教师权重同级的 tokenizer 目录')
    p.add_argument('--data-path', type=Path, default=ROOT / 'Dataset/datasets/mingmind/sft_datasets/sft_mingsi_identity.jsonl')
    p.add_argument('--val-data-path', type=Path, help='可选：独立验证集，不能是训练集本身')
    p.add_argument('--output-dir', type=Path, default=ROOT / 'checkpoints/distillation_identity_81m')
    p.add_argument('--resume', type=Path, help='本脚本生成的完整 latest.pt')
    p.add_argument('--alpha', type=float, default=0.5, help='CE 权重；总目标为 alpha*CE+(1-alpha)*T^2*KL+学生辅助损失')
    p.add_argument('--temperature', type=float, default=1.5, help='教师与学生共同使用的蒸馏温度')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=2, help='每张卡每次前向的样本数')
    p.add_argument('--seq-len', type=int, default=384)
    p.add_argument('--accumulation-steps', type=int, default=4)
    p.add_argument('--learning-rate', type=float, default=5e-6)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'), default='float16')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--add-system-ratio', type=float, default=0.0, help='随机加入默认 system 的概率；身份蒸馏默认关闭')
    p.add_argument('--empty-think-ratio', type=float, default=1.0)
    p.add_argument('--log-interval', type=int, default=10)
    p.add_argument('--save-interval', type=int, default=50)
    p.add_argument('--eval-interval', type=int, default=50)
    p.add_argument('--eval-batches', type=int, default=50)
    p.add_argument('--max-steps', type=int, default=0, help='限制成功更新总数，0 为完整 epochs')
    args = p.parse_args()
    for name in ('epochs', 'batch_size', 'seq_len', 'accumulation_steps', 'log_interval',
                 'save_interval', 'eval_interval', 'eval_batches'):
        if getattr(args, name) <= 0:
            p.error(name + ' 必须为正整数')
    if args.seq_len < 2 or args.max_steps < 0 or args.num_workers < 0:
        p.error('seq-len 至少为 2；max-steps 和 num-workers 不能为负')
    for name in ('learning_rate', 'grad_clip', 'temperature'):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            p.error(name + ' 必须为有限正数')
    if (not 0 <= args.alpha <= 1 or not 0 <= args.warmup_ratio < 1
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0):
        p.error('alpha、warmup-ratio 或 weight-decay 无效')
    if not 0 <= args.add_system_ratio <= 1 or not 0 <= args.empty_think_ratio <= 1:
        p.error('add-system-ratio 和 empty-think-ratio 必须在 [0,1] 内')
    if args.val_data_path and args.val_data_path.resolve() == args.data_path.resolve():
        p.error('验证集不能与训练集是同一个文件')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    finally:
        # ========== 9. 清理分布式进程 ==========
        if dist.is_initialized():
            dist.destroy_process_group()
