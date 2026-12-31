"""MingMind PPO：在线生成回答，用奖励模型打分，并更新策略与 Critic。"""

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
from copy import deepcopy

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from trainer.rollout_engine import TorchRolloutEngine, completion_logps, encode_prompts
from trainer.trainer_utils import (
    LMForRewardModel, Logger, ResumeBatchSampler, add_rl_arguments, amp_context, build_optimizer,
    create_grad_scaler, init_rl_policy, load_checkpoint, log_metrics, prepare_rl_paths,
    restore_rng, rl_checkpoint_signature, save_checkpoint, save_model, save_run_config, setup_device,
    setup_seed, step_optimizer, sum_across_ranks, unwrap_model, validate_rl_arguments,
)
from utiles.mm_datasets import RLAIFDataset


class CriticModel(nn.Module):
    """从初始策略复制主干，用标量头估计每个生成动作前的状态价值。"""
    def __init__(self, actor):
        super().__init__()
        self.model = deepcopy(actor.model)
        self.value_head = nn.Linear(actor.config.hidden_size, 1, device=actor.lm_head.weight.device)
        nn.init.zeros_(self.value_head.weight)
        nn.init.zeros_(self.value_head.bias)

    def forward(self, input_ids, attention_mask, num_tokens):
        hidden, _, aux_loss = self.model(input_ids, attention_mask=attention_mask)
        # 从提示末位到倒数第二个输入位置，分别对应接下来的各个回答 token。
        values = self.value_head(hidden[:, -(num_tokens + 1):-1]).squeeze(-1)
        return values.float(), aux_loss


class ActorCritic(nn.Module):
    """训练时通过同一个 DDP 前向更新 actor 和 critic。"""
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.critic = CriticModel(actor)

    @property
    def config(self):
        return self.actor.config

    def forward(self, input_ids, attention_mask, num_tokens):
        policy = self.actor(input_ids, attention_mask=attention_mask, logits_to_keep=num_tokens + 1)
        values, critic_aux = self.critic(input_ids, attention_mask, num_tokens)
        return policy.logits, values, policy.aux_loss + critic_aux


@torch.no_grad()
def estimate_advantages(values, mask, rewards, gamma, lam):
    """把标量奖励落到最后一个有效回答 token，再逆序计算 GAE。"""
    lengths = mask.sum(dim=1)
    token_rewards = torch.zeros_like(values)
    token_rewards.scatter_(1, (lengths - 1).unsqueeze(1), rewards.unsqueeze(1))
    advantages = torch.zeros_like(values)
    next_value = carry = torch.zeros_like(rewards)
    # 模型对实际生成的整段片段打分，EOS 和长度上限都结束本次轨迹。
    for t in range(values.size(1) - 1, -1, -1):
        delta = token_rewards[:, t] + gamma * next_value - values[:, t]
        carry = (delta + gamma * lam * carry).masked_fill(~mask[:, t], 0)
        advantages[:, t] = carry
        next_value = values[:, t].masked_fill(~mask[:, t], 0)
    returns = advantages + values

    moments = torch.stack([advantages.sum(), advantages.square().sum(), mask.sum().float()])
    total, squares, count = sum_across_ranks(moments)
    # 单 token 的批次无法估计方差，保留原始优势以便学习。
    if count.item() > 1:
        mean = total / count
        variance = (squares / count - mean.square()).clamp_min(0)
        advantages = (advantages - mean) * (variance + 1e-8).rsqrt()
    return advantages.masked_fill(~mask, 0), returns


def update_ppo(sample, rewards, reference_logps, step):
    """对同一批回答做多轮更新，固定旧策略 logprob 和旧价值。"""
    mask = sample.completion_mask
    response_width = sample.completion_ids.size(1)
    with torch.no_grad(), amp_context(device, args.dtype):
        old_values, _ = unwrap_model(model).critic(sample.output_ids, sample.attention_mask, response_width)
    advantages, returns = estimate_advantages(old_values, mask, rewards, args.gamma, args.lam)
    totals = torch.zeros(7, device=device)
    early_stop = False

    for _ in range(args.update_iters):
        order = torch.randperm(len(rewards), device=device)
        minibatches = order.split(args.mini_batch_size)
        for start in range(0, len(minibatches), args.accumulation_steps):
            group = minibatches[start:start + args.accumulation_steps]
            group_tokens = sum_across_ranks(mask[torch.cat(group)].sum()).clamp_min(1)
            group_stats = torch.zeros_like(totals)
            for i, rows in enumerate(group):
                valid = mask[rows]
                sync = model.no_sync() if world > 1 and i < len(group) - 1 else nullcontext()
                with sync:
                    with amp_context(device, args.dtype):
                        logits, values, aux = model(
                            sample.output_ids[rows], sample.attention_mask[rows], response_width)
                    logps = completion_logps(logits, sample.completion_ids[rows], args.temperature)
                    log_ratio = logps[valid] - sample.per_token_logps[rows][valid]
                    ratio = log_ratio.clamp(max=20).exp()
                    clipped_ratio = ratio.clamp(1 - args.clip_epsilon, 1 + args.clip_epsilon)
                    advantage = advantages[rows][valid]
                    policy_sum = -torch.minimum(ratio * advantage, clipped_ratio * advantage).sum()
                    kl_delta = (reference_logps[rows][valid] - logps[valid]).clamp(max=20)
                    kl_sum = (kl_delta.expm1() - kl_delta).sum()

                    previous_values = old_values[rows][valid]
                    clipped_values = previous_values + (values[valid] - previous_values).clamp(
                        -args.cliprange_value, args.cliprange_value)
                    targets = returns[rows][valid]
                    value_sum = 0.5 * torch.maximum((values[valid] - targets).square(),
                                                    (clipped_values - targets).square()).sum()
                    tokens = valid.sum()
                    loss = policy_sum + args.vf_coef * value_sum + args.kl_coef * kl_sum + aux.float() * tokens
                    scaler.scale(loss * (world / group_tokens)).backward()

                approx_kl = 0.5 * log_ratio.detach().square().sum()
                clipped = (ratio.detach().sub(1).abs() > args.clip_epsilon).sum()
                group_stats += torch.stack([loss.detach(), policy_sum.detach(), value_sum.detach(),
                                            kl_sum.detach(), approx_kl, clipped.float(), tokens.float()])

            # 所有进程同时接受或丢弃本组梯度，避免各卡走进不同的 DDP 更新。
            group_stats = sum_across_ranks(group_stats)
            totals += group_stats
            if args.early_stop_kl and (group_stats[4] / group_tokens).item() > args.early_stop_kl:
                optimizer.zero_grad(set_to_none=True)
                early_stop = True
                break
            step = step_optimizer(model, optimizer, scaler, step, total_steps, args.grad_clip, args.warmup_ratio)
        if early_stop:
            break

    loss, policy, value, kl, approx_kl, clipped = (totals[:-1] / totals[-1].clamp_min(1)).tolist()
    metrics = {'train_loss': loss, 'policy_loss': policy, 'value_loss': value, 'reference_kl': kl,
               'approx_kl': approx_kl, 'clip_fraction': clipped, 'early_stop': early_stop,
               'critic_learning_rate': optimizer.param_groups[-1]['lr']}
    return step, metrics


def train_epoch(epoch, loader, iters, start_batch=0, step=0):
    """按批次生成回答、计算奖励、更新参数，并在更新结束后保存断点。"""
    model.train()
    for batch_number, histories in enumerate(loader, start=start_batch + 1):
        rollout_number = epoch * iters + batch_number
        started = time.perf_counter()

        # 1. 使用当前策略在线生成，保留回答 token 的旧 logprob。
        ids, mask = encode_prompts(engine.tokenizer, histories, args.max_prompt_length, device)
        samples = engine.rollout(ids, mask, 1, args.max_new_tokens, args.temperature)

        # 2. 对完整回答打分，同时算出参考策略对相同动作的 logprob。
        with torch.no_grad(), amp_context(device, args.dtype):
            logits = reference(samples.output_ids, attention_mask=samples.attention_mask,
                               logits_to_keep=samples.completion_ids.size(1) + 1).logits
            reference_logps = completion_logps(logits, samples.completion_ids, args.temperature)
        del logits
        scores = [reward_model.get_score(history, completion)
                  for history, completion in zip(histories, samples.completions)]
        rewards = torch.tensor(scores, dtype=torch.float32, device=device)

        # 3. 用 GAE 和裁剪目标联合更新策略与 Critic。
        step, stats = update_ppo(samples, rewards, reference_logps, step)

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
    model = ActorCritic(actor)
    optimizer = build_optimizer(actor, args.learning_rate, args.weight_decay)
    for group in optimizer.param_groups:
        group['base_lr'] = args.learning_rate
    # 两组参数有各自的学习率，共用一次 AMP 更新。
    critic_optimizer = build_optimizer(model.critic, args.critic_learning_rate, args.weight_decay)
    for group in critic_optimizer.param_groups:
        optimizer.add_param_group({**group, 'base_lr': args.critic_learning_rate})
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
        raise RuntimeError('没有完成优化器更新，请检查梯度溢出或 PPO 的 KL 早停阈值')
    save_model(actor, export_path, stage=args.stage, tokenizer_sha256=signature['tokenizer_sha256'],
               chat_template_sha256=template_hash)
    Logger(f'策略导出至 {export_path}')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_rl_arguments(p, stage='ppo')
    p.set_defaults(num_generations=1)
    p.add_argument('--ppo-update-iters', '--ppo_update_iters', dest='update_iters', type=int, default=2)
    p.add_argument('--critic-learning-rate', '--critic_learning_rate', type=float, default=5e-7)
    p.add_argument('--clip-epsilon', '--clip_epsilon', type=float, default=0.2)
    p.add_argument('--cliprange-value', '--cliprange_value', type=float, default=0.2)
    p.add_argument('--vf-coef', '--vf_coef', type=float, default=0.5)
    p.add_argument('--kl-coef', '--kl_coef', type=float, default=0.02)
    p.add_argument('--gamma', type=float, default=1.0)
    p.add_argument('--lam', type=float, default=0.95)
    p.add_argument('--early-stop-kl', '--early_stop_kl', type=float, default=0.25, help='0 关闭 KL 早停')
    args = p.parse_args()
    validate_rl_arguments(p, args)
    if not 0 < args.clip_epsilon < 1 or not 0 <= args.gamma <= 1 or not 0 <= args.lam <= 1:
        p.error('clip-epsilon 必须在 (0,1)，gamma 和 lam 必须在 [0,1]')
    for name in ('critic_learning_rate', 'cliprange_value', 'vf_coef', 'kl_coef', 'early_stop_kl'):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            p.error(f'{name} 必须为有限非负数')
    if args.critic_learning_rate == 0 or args.cliprange_value == 0:
        p.error('critic-learning-rate 和 cliprange-value 必须大于 0')
    return args


if __name__ == '__main__':
    try:
        run(parse_args())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
