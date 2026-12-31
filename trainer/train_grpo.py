"""MingMind GRPO：对同一对话独立采样多个回答，用组内相对奖励更新策略。"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import datasets  # noqa: F401，先于 torch 导入，兼容部分 Windows 环境
import argparse
import math
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from trainer.rollout_engine import TorchRolloutEngine, completion_logps, encode_prompts
from trainer.trainer_utils import (
    LMForRewardModel, Logger, ResumeBatchSampler, add_rl_arguments, amp_context, build_optimizer,
    create_grad_scaler, init_rl_policy, load_checkpoint, log_metrics, prepare_rl_paths,
    restore_rng, rl_checkpoint_signature, save_checkpoint, save_model, save_run_config, setup_device,
    setup_seed, step_optimizer, sum_across_ranks, validate_rl_arguments,
)
from utiles.mm_datasets import RLAIFDataset


def group_advantages(rewards, num_generations):
    """以同一提示的候选为一组，相同奖励时该组优势均为零。"""
    scores = rewards.reshape(-1, num_generations)
    centered = scores - scores.mean(dim=1, keepdim=True)
    return (centered / (scores.std(dim=1, unbiased=False, keepdim=True) + 1e-4)).flatten()


def completion_means(values, mask):
    return values.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def update_grpo(sample, rewards, reference_logps, step):
    """先计算组内优势，再按对话分组做小批次反向。"""
    advantages = group_advantages(rewards, args.num_generations)
    prompt_indices = torch.arange(rewards.numel(), device=device).view(-1, args.num_generations)
    totals = torch.zeros(5, device=device)

    for _ in range(args.update_iters):
        order = torch.randperm(len(prompt_indices), device=device)
        minibatches = order.split(args.mini_batch_size)
        for start in range(0, len(minibatches), args.accumulation_steps):
            group = minibatches[start:start + args.accumulation_steps]
            count = sum(indices.numel() for indices in group) * args.num_generations
            group_count = sum_across_ranks(totals.new_tensor(count))
            for i, indices in enumerate(group):
                rows = prompt_indices[indices].flatten()
                mask = sample.completion_mask[rows]
                completion_ids = sample.completion_ids[rows]
                advantage = advantages[rows].unsqueeze(1)
                sync = model.no_sync() if world > 1 and i < len(group) - 1 else nullcontext()
                with sync:
                    with amp_context(device, args.dtype):
                        output = model(sample.output_ids[rows], attention_mask=sample.attention_mask[rows],
                                             logits_to_keep=completion_ids.size(1) + 1)
                    logps = completion_logps(output.logits, completion_ids, args.temperature)
                    log_ratio = (logps - sample.per_token_logps[rows]).masked_fill(~mask, 0)
                    kl_delta = (reference_logps[rows] - logps).clamp(max=20)
                    kl_tokens = kl_delta.expm1() - kl_delta
                    if args.loss_type == 'cispo':
                        weights = log_ratio.clamp(max=math.log(args.epsilon_high)).exp().detach()
                        policy_tokens = -weights * advantage * logps
                    else:
                        ratio = log_ratio.clamp(max=20).exp()
                        clipped_ratio = ratio.clamp(1 - args.epsilon, 1 + args.epsilon)
                        policy_tokens = -torch.minimum(ratio * advantage, clipped_ratio * advantage)

                    # 先在回答内取平均，再平均所有回答，避免长回答占据更大权重。
                    policy_sum = completion_means(policy_tokens, mask).sum()
                    kl_sum = completion_means(kl_tokens, mask).sum()
                    aux_sum = output.aux_loss.float() * rows.numel()
                    loss = policy_sum + args.beta * kl_sum + aux_sum
                    scaler.scale(loss * (world / group_count)).backward()
                totals += torch.stack([loss.detach(), policy_sum.detach(), kl_sum.detach(),
                                       aux_sum.detach(), totals.new_tensor(rows.numel())])
            step = step_optimizer(model, optimizer, scaler, step, total_steps, args.grad_clip, args.warmup_ratio)

    totals = sum_across_ranks(totals)
    loss, policy, kl, aux = (totals[:-1] / totals[-1]).tolist()
    grouped = rewards.view(-1, args.num_generations)
    spreads = grouped.amax(dim=1) - grouped.amin(dim=1)
    spread_stats = sum_across_ranks(torch.stack([spreads.sum(), (spreads == 0).float().sum(),
                                               spreads.new_tensor(spreads.numel())]))
    spread, ties = (spread_stats[:2] / spread_stats[2]).tolist()
    metrics = {'train_loss': loss, 'policy_loss': policy, 'reference_kl': kl, 'aux_loss': aux,
               'reward_spread': spread, 'tied_group_fraction': ties}
    return step, metrics


def train_epoch(epoch, loader, iters, start_batch=0, step=0):
    """按批次生成回答、计算奖励、更新参数，并在更新结束后保存断点。"""
    model.train()
    for batch_number, histories in enumerate(loader, start=start_batch + 1):
        rollout_number = epoch * iters + batch_number
        started = time.perf_counter()

        # 1. 使用当前策略在线生成，保留回答 token 的旧 logprob。
        ids, mask = encode_prompts(engine.tokenizer, histories, args.max_prompt_length, device)
        samples = engine.rollout(ids, mask, args.num_generations, args.max_new_tokens, args.temperature)

        # 2. 对完整回答打分，同时算出参考策略对相同动作的 logprob。
        with torch.no_grad(), amp_context(device, args.dtype):
            logits = reference(samples.output_ids, attention_mask=samples.attention_mask,
                               logits_to_keep=samples.completion_ids.size(1) + 1).logits
            reference_logps = completion_logps(logits, samples.completion_ids, args.temperature)
        del logits
        repeated_histories = [history for history in histories for _ in range(args.num_generations)]
        scores = [reward_model.get_score(history, completion)
                  for history, completion in zip(repeated_histories, samples.completions)]
        rewards = torch.tensor(scores, dtype=torch.float32, device=device)

        # 3. 用组内相对优势和裁剪目标更新策略。
        step, stats = update_grpo(samples, rewards, reference_logps, step)

        # 4. 记录指标，保存下一批次的位置。
        counts = torch.stack([
            samples.completion_mask.sum().float(), rewards.sum(), rewards.new_tensor(rewards.numel()),
        ])
        tokens, reward_sum, responses = sum_across_ranks(counts).tolist()
        metrics = {'epoch': epoch + 1, 'batch': batch_number, 'step': step,
                   'rollout': rollout_number, 'learning_rate': optimizer.param_groups[0]['lr'],
                   'reward': reward_sum / responses, 'response_length': tokens / responses,
                   'tokens_per_second': tokens / (time.perf_counter() - started), **stats}
        log_metrics(metrics, args.output_dir, print_log=False)
        finished = rollout_number == rollout_limit
        if rollout_number % args.log_interval == 0 or finished:
            Logger(f"Epoch {epoch + 1} | rollout {rollout_number}/{rollout_limit} | step {step} | "
                   f"loss {stats['train_loss']:.4f} | reward {metrics['reward']:.4f} | "
                   f"KL(ref) {stats['reference_kl']:.4f} | 回答 {metrics['response_length']:.1f} tokens")
        if args.debug_interval and rollout_number % args.debug_interval == 0:
            Logger(f"采样示例：{samples.completions[0]!r}，奖励 {rewards[0].item():.4f}")
        if rollout_number % args.save_interval == 0 or batch_number == iters or finished:
            next_epoch, next_batch = (epoch + 1, 0) if batch_number == iters else (epoch, batch_number)
            save_checkpoint(model, optimizer, scaler, args.output_dir, signature,
                            next_epoch, next_batch, step, device)
        if finished:
            break
    return step


def run(options):
    global args, device, world, model, optimizer, scaler, signature, total_steps, rollout_limit
    global engine, reference, reward_model
    args = options

    # ========== 1. 初始化环境、随机种子和输出目录 ==========
    device, rank, world = setup_device(args.device, args.dtype)
    setup_seed(args.seed)
    reward_path, export_path = prepare_rl_paths(args)

    # ========== 2. 加载策略、冻结参考模型和奖励模型 ==========
    actor, reference, tokenizer, template_hash = init_rl_policy(args, device)
    reward_model = LMForRewardModel(reward_path, device=args.reward_device or device,
                                    dtype=getattr(torch, args.dtype))
    actor.to(device)
    engine = TorchRolloutEngine(actor, tokenizer, device, args.dtype)

    # ========== 3. 数据加载与分布式采样 ==========
    dataset = RLAIFDataset(args.data_path)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed)
    batches = BatchSampler(sampler, args.batch_size, drop_last=False)
    rollout_limit = min(args.max_rollouts or len(batches) * args.epochs, len(batches) * args.epochs)

    # ========== 4. 设置优化器和续训签名 ==========
    model = actor
    optimizer = build_optimizer(actor, args.learning_rate, args.weight_decay)
    for group in optimizer.param_groups:
        group['base_lr'] = args.learning_rate
    scaler = create_grad_scaler(device, args.dtype)
    full, tail = divmod(len(sampler), args.batch_size)
    groups_per_batch = args.update_iters * math.ceil(
        args.batch_size / (args.mini_batch_size * args.accumulation_steps))
    tail_groups = args.update_iters * math.ceil(tail / (args.mini_batch_size * args.accumulation_steps))
    full_epochs, remaining = divmod(rollout_limit, len(batches))
    total_steps = (full_epochs * (full * groups_per_batch + tail_groups)
                   + remaining * groups_per_batch)
    signature = rl_checkpoint_signature(args, actor.config, dataset, world, total_steps, template_hash, reward_path)

    # ========== 5. 恢复训练模型、优化器、随机状态与数据位置 ==========
    epoch = next_batch = step = 0
    checkpoint = None
    if args.resume:
        checkpoint = load_checkpoint(args.resume, model, optimizer, scaler, signature)
        epoch, next_batch, step = checkpoint['epoch'], checkpoint['next_batch'], checkpoint['step']
    if world > 1:
        model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None)
    if checkpoint:
        restore_rng(checkpoint['rng_states'][rank], device)
        del checkpoint
    else:
        setup_seed(args.seed + rank)
    save_run_config(args.output_dir, actor.config, args, tokenizer)
    Logger(f'{args.stage.upper()} | 对话 {len(dataset):,} 条 | 每卡提示 {args.batch_size} 条 | '
           f'每条采样 {args.num_generations} 个回答 | 进程 {world}')
    Logger(f'策略 {args.from_weight} | 奖励模型 {reward_path}')

    # ========== 6. 在线采样、打分和更新 ==========
    for current_epoch in range(epoch, args.epochs):
        skip = next_batch if current_epoch == epoch else 0
        if current_epoch * len(batches) + skip >= rollout_limit:
            break
        sampler.set_epoch(current_epoch)
        loader = DataLoader(dataset, batch_sampler=ResumeBatchSampler(batches, skip),
                            collate_fn=RLAIFDataset.collate_fn, num_workers=args.num_workers,
                            generator=torch.Generator().manual_seed(args.seed + current_epoch))

        step = train_epoch(current_epoch, loader, len(batches), start_batch=skip, step=step)

    # ========== 7. 导出对话策略，latest.pt 保存完整续训状态 ==========
    if not step:
        raise RuntimeError('没有完成优化器更新，请检查梯度溢出')
    save_model(actor, export_path, stage=args.stage, tokenizer_sha256=signature['tokenizer_sha256'],
               chat_template_sha256=template_hash)
    Logger(f'策略导出至 {export_path}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_rl_arguments(p, stage='grpo')
    p.add_argument('--num-generations', '--num_generations', type=int, default=4)
    p.add_argument('--grpo-update-iters', dest='update_iters', type=int, default=1)
    p.add_argument('--loss-type', '--loss_type', choices=('grpo', 'cispo'), default='grpo')
    p.add_argument('--beta', type=float, default=0.1, help='参考策略 KL 系数')
    p.add_argument('--epsilon', type=float, default=0.2, help='GRPO 概率比裁剪范围')
    p.add_argument('--epsilon-high', '--epsilon_high', type=float, default=5.0, help='CISPO 权重上限')
    args = p.parse_args()
    validate_rl_arguments(p, args)
    if args.num_generations < 2:
        p.error('GRPO 至少需要两个候选回答')
    if not 0 < args.epsilon < 1 or not math.isfinite(args.epsilon_high) or args.epsilon_high < 1:
        p.error('epsilon 必须在 (0,1)，epsilon-high 必须为不小于 1 的有限数')
    if not math.isfinite(args.beta) or args.beta < 0:
        p.error('beta 必须为有限非负数')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
