"""预训练、SFT 等阶段共享的训练工具。

导入本模块时不加载 transformers；init_model 调用时才加载本项目模型和 Tokenizer。

设备/精度：setup_device、amp_context、create_grad_scaler
优化/复现：build_optimizer、learning_rate、setup_seed、rng_state、restore_rng
保存/恢复：save_checkpoint、load_checkpoint、save_model
多卡时所有 rank 必须在同一个更新边界调用 save_checkpoint。
"""

import math
import os
import random
import hashlib
import json
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def Logger(content):
    """仅主进程打印，避免多卡重复输出。"""
    if is_main_process():
        print(content, flush=True)


def setup_device(device="cuda", dtype="float16"):
    """兼容 python / torchrun，返回 (device, rank, world_size)。"""
    device = str(device)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        device = torch.device("cuda", local_rank) if device.startswith("cuda") else torch.device("cpu")
    else:
        device = torch.device(device)
    if device.type == "cuda":
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(device)
    if dtype == "bfloat16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("当前 GPU 不支持 BF16；2080 Ti 请使用 float16")
    if world > 1:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo")
    return device, rank, world


def setup_seed(seed):
    """设置 Python、NumPy（若已安装）和 PyTorch 随机种子。"""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def amp_context(device, dtype):
    """CPU 保持 FP32；CUDA 按 dtype 启用自动混合精度。"""
    device = torch.device(device)
    if dtype not in ("float16", "bfloat16", "float32"):
        raise ValueError("dtype 必须为 float16、bfloat16 或 float32")
    if device.type != "cuda" or dtype == "float32":
        return nullcontext()
    return torch.autocast("cuda", dtype=getattr(torch, dtype))


def create_grad_scaler(device, dtype):
    """FP16 需要梯度缩放；FP32 / BF16 不启用。"""
    return torch.amp.GradScaler("cuda", enabled=torch.device(device).type == "cuda" and dtype == "float16")


def learning_rate(step, total, base, warmup_ratio=0.03):
    """按成功更新次数计算 warmup + cosine，最终降至初始学习率的 10%。"""
    if step < 0 or total <= 0 or base <= 0 or not 0 <= warmup_ratio < 1:
        raise ValueError("学习率日程参数无效")
    warmup = min(int(total * warmup_ratio), max(0, total - 1))
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup - 1)
    return base * (0.1 + 0.9 * (1 + math.cos(math.pi * min(progress, 1))) / 2)


def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    """保留原示例的调用名称，默认不加 warmup。"""
    return learning_rate(current_step, total_steps, lr, warmup_ratio)


def build_optimizer(model, learning_rate, weight_decay=0.1, betas=(0.9, 0.95)):
    """AdamW：仅优化可训练参数，一维归一化权重/偏置不衰减，共享参数只计一次。"""
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("模型没有可训练参数")
    return torch.optim.AdamW([
        {"params": [parameter for parameter in parameters if parameter.ndim >= 2], "weight_decay": weight_decay},
        {"params": [parameter for parameter in parameters if parameter.ndim < 2], "weight_decay": 0.0},
    ], lr=learning_rate, betas=betas)


def get_model_params(model):
    """返回去重后的总参数量、可训练参数量（不是百万单位）。"""
    return {"total": sum(parameter.numel() for parameter in model.parameters()),
            "trainable": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)}


def unwrap_model(model):
    """取出 DDP / torch.compile 包装内的原始模型。"""
    while isinstance(model, DistributedDataParallel) or hasattr(model, "_orig_mod"):
        model = model.module if isinstance(model, DistributedDataParallel) else model._orig_mod
    return model


class ResumeBatchSampler:
    """包装已有 BatchSampler，跳过已完成的 batch，不读取或分词已消费样本。"""

    def __init__(self, sampler, start=0):
        if start < 0:
            raise ValueError("跳过的 batch 数不能为负")
        self.sampler, self.start = sampler, start

    def __iter__(self):
        return islice(iter(self.sampler), self.start, None)

    def __len__(self):
        return max(0, len(self.sampler) - self.start)


def rng_state(device):
    """记录当前进程的随机状态，不改变随机数序列。"""
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    try:
        import numpy as np
        state["numpy"] = np.random.get_state()
    except ImportError:
        pass
    if torch.device(device).type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    # 兼容旧 checkpoint：原脚本未记录 NumPy 状态。
    if "numpy" in state:
        import numpy as np
        np.random.set_state(state["numpy"])
    if torch.device(device).type == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def atomic_torch_save(value, path):
    """同目录写临时文件后替换，避免中断覆盖已有文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def save_checkpoint(model, optimizer, scaler, output_dir, signature, epoch, next_batch, step, device):
    """所有 rank 在完成 optimizer 更新、清空梯度后调用；仅 rank 0 写文件。

    signature 由调用方定义，用于检查阶段、数据、词表与训练日程。
    不保存未应用的累积梯度，调用方必须传入下一 batch 的位置。
    """
    world = dist.get_world_size() if dist.is_initialized() else 1
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, rng_state(device))
    else:
        states[0] = rng_state(device)
    if is_main_process():
        raw = unwrap_model(model)
        checkpoint = {"model": raw.state_dict(), "config": raw.config.to_dict(),
                      "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": epoch, "next_batch": next_batch, "step": step,
                      "signature": signature, "rng_states": states}
        atomic_torch_save(checkpoint, Path(output_dir) / "latest.pt")
    if world > 1:
        dist.barrier()


def load_checkpoint(path, model, optimizer, scaler, signature):
    """恢复模型/优化器/缩放器并返回进度；只加载自己生成的可信断点。

    随机状态需在构建 DDP 之后调用 restore_rng(checkpoint['rng_states'][rank], device)。
    文件结构与本项目原 train_pretrain.py 的 latest.pt 兼容。
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["signature"] != signature:
        saved = checkpoint["signature"]
        changed = sorted(key for key in set(saved) | set(signature) if saved.get(key) != signature.get(key))
        raise ValueError("续训配置/数据/词表/卡数/日程发生变化：" + ", ".join(changed))
    unwrap_model(model).load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint


def save_model(model, path, **metadata):
    """主进程导出 CPU 权重及配置；metadata 可包含词表哈希、训练阶段等信息。"""
    if is_main_process():
        raw = unwrap_model(model)
        reserved = {"model", "config"} & metadata.keys()
        if reserved:
            raise ValueError("metadata 不能覆盖 model/config")
        atomic_torch_save({"config": raw.config.to_dict(),
                           "model": {key: value.detach().cpu() for key, value in raw.state_dict().items()},
                           **metadata}, path)


def init_model(tokenizer_dir, device, config_path=None):
    """加载本地 Tokenizer，按实际词表构建 MingMind；重依赖只在调用时导入。"""
    from transformers import PreTrainedTokenizerFast
    from model.model_mingmind import MingMindConfig, MingMindForCausalLM

    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
    values = json.loads(Path(config_path).read_text(encoding="utf-8")) if config_path else {}
    values.update(vocab_size=len(tokenizer), bos_token_id=tokenizer.bos_token_id,
                  eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                  document_end_token_id=tokenizer.convert_tokens_to_ids("<|endoftext|>"))
    model = MingMindForCausalLM(MingMindConfig(**values))
    return model.to(device), tokenizer


def checkpoint_signature(args, config, dataset, world_size, total_steps):
    """集中维护续训校验信息，与已有 latest.pt 的 signature 字段兼容。"""
    token_hash = hashlib.sha256((Path(args.tokenizer_dir) / "tokenizer.json").read_bytes()).hexdigest()
    result = {"config": config.to_dict(), "tokenizer_sha256": token_hash,
              "dataset_fingerprint": dataset.samples._fingerprint,
              "dataset_length": len(dataset), "world_size": world_size, "total_steps": total_steps}
    for name in ("batch_size", "seq_len", "accumulation_steps", "seed", "dtype", "learning_rate",
                 "weight_decay", "warmup_ratio", "grad_clip"):
        result[name] = getattr(args, name)
    return result


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def init_rl_policy(args, device):
    """从项目的 SFT 导出恢复 actor，并保留一份冻结的初始策略。"""
    from transformers import PreTrainedTokenizerFast
    from model.model_mingmind import MingMindConfig, MingMindForCausalLM

    path = args.from_weight
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or not {'config', 'model'} <= payload.keys():
        raise ValueError('--from-weight 需要本项目导出的对话模型权重')
    if payload.get('stage') not in {'full_sft', 'sft', 'distillation', 'ppo', 'grpo', 'dpo'}:
        raise ValueError('--from-weight 需要本项目导出的对话模型权重')
    if args.tokenizer_dir is None:
        args.tokenizer_dir = path.parent / 'tokenizer'
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(args.tokenizer_dir), local_files_only=True)
    config = MingMindConfig(**payload['config'])
    actual = (len(tokenizer), tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
    expected = (config.vocab_size, config.bos_token_id, config.eos_token_id, config.pad_token_id)
    token_hash = file_sha256(args.tokenizer_dir / 'tokenizer.json')
    if actual != expected or token_hash != payload.get('tokenizer_sha256'):
        raise ValueError('Tokenizer 与策略权重不一致')
    template_hash = hashlib.sha256(tokenizer.get_chat_template().encode('utf-8')).hexdigest()
    saved_template = payload.get('chat_template_sha256')
    if saved_template and template_hash != saved_template:
        raise ValueError('对话模板与策略权重不一致')
    if args.seq_len > config.max_position_embeddings:
        raise ValueError('提示词与生成长度之和超出策略模型的上下文容量')

    # 同一策略在采样和更新时要产生同一分布。保留训练模式，MoE 仍计算辅助损失。
    config.dropout = 0.0
    actor = MingMindForCausalLM(config)
    reference = MingMindForCausalLM(config)
    actor.load_state_dict(payload['model'], strict=True)
    reference.load_state_dict(payload['model'], strict=True)
    del payload
    reference.requires_grad_(False)
    return actor, reference.to(device).eval(), tokenizer, template_hash


def sum_across_ranks(value):
    """求各进程的和，保留原张量与计算图。"""
    total = value.detach().clone()
    if dist.is_initialized():
        dist.all_reduce(total)
    return total


def step_optimizer(model, optimizer, scaler, step, total_steps, grad_clip, warmup_ratio):
    """设置各参数组学习率，裁剪梯度；FP16 溢出时计数不前进。"""
    for group in optimizer.param_groups:
        group['lr'] = get_lr(step, total_steps, group['base_lr'], warmup_ratio)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip,
                                  error_if_nonfinite=not scaler.is_enabled())
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return step + int(scaler.get_scale() >= old_scale)


def prepare_rl_paths(args):
    """解析权重与导出路径，避免把结果写入来源目录。"""
    args.output_dir = args.output_dir.resolve()
    reward_path = args.reward_model_path
    if reward_path.is_dir():
        reward_path = reward_path / 'reward_model.pt'
    if args.output_dir in {args.from_weight.resolve().parent, reward_path.resolve().parent}:
        raise ValueError('output-dir 必须与策略、奖励来源目录分开')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_path = args.output_dir / f'{args.stage}_model.pt'
    if not args.resume and any(path.exists() for path in (args.output_dir / 'latest.pt', export_path)):
        raise FileExistsError('输出目录已有权重，请指定 --resume 或使用新的 --output-dir')
    return reward_path, export_path


def rl_checkpoint_signature(args, config, dataset, world, total_steps, template_hash, reward_path):
    """继续使用原 PPO/GRPO 断点字段，并校验初始策略和奖励权重。"""
    signature = checkpoint_signature(args, config, dataset, world, total_steps)
    ignored = {'device', 'resume', 'from_weight', 'tokenizer_dir', 'data_path', 'output_dir',
               'reward_model_path', 'log_interval', 'save_interval', 'debug_interval'}
    signature.update(stage=args.stage, chat_template_sha256=template_hash,
                     policy_sha256=file_sha256(args.from_weight), reward_sha256=file_sha256(reward_path),
                     rl_options={key: value for key, value in vars(args).items() if key not in ignored})
    return signature


def add_rl_arguments(p, stage):
    """为 PPO 和 GRPO 添加相同的模型、数据与采样参数。"""
    root = Path(__file__).resolve().parents[1]
    policy = root / 'checkpoints/sft/full_sft_model.pt'
    reward = root / 'checkpoints/reward'
    p.set_defaults(stage=stage)
    p.add_argument('--from-weight', '--from_weight', type=Path, default=policy, help='SFT 导出权重文件')
    p.add_argument('--reward-model-path', '--reward_model_path', type=Path, default=reward)
    p.add_argument('--tokenizer-dir', type=Path, help='默认读取策略权重同级 tokenizer')
    p.add_argument('--data-path', '--data_path', type=Path,
                   default=root / 'Dataset/datasets/mingmind/rl_datasets/rlaif.jsonl')
    p.add_argument('--output-dir', '--save_dir', type=Path, default=root / f'checkpoints/{stage}_mingmind')
    p.add_argument('--resume', type=Path, help='当前训练生成的可信 latest.pt，仍需提供原始策略和奖励模型')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--reward-device', help='默认与策略同设备，显存紧张时可使用 cpu')
    p.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'), default='float16')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--batch-size', '--batch_size', type=int, default=2, help='每卡每次采样的对话数')
    p.add_argument('--mini-batch-size', '--mini_batch_size', type=int, default=1, help='单次反向的对话数')
    p.add_argument('--accumulation-steps', '--accumulation_steps', type=int, default=2)
    p.add_argument('--max-prompt-length', '--max_seq_len', type=int, default=384)
    p.add_argument('--max-new-tokens', '--max_gen_len', type=int, default=128)
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--learning-rate', '--learning_rate', type=float, default=3e-7)
    p.add_argument('--weight-decay', type=float, default=0.01)
    p.add_argument('--warmup-ratio', type=float, default=0.03)
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--num-workers', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-interval', type=int, default=10)
    p.add_argument('--save-interval', type=int, default=100, help='每若干次 rollout 保存断点')
    p.add_argument('--debug-interval', type=int, default=0, help='每若干次 rollout 打印采样，0 为关闭')
    p.add_argument('--max-rollouts', type=int, default=0, help='仅跑指定次数的采样批次，0 为完整训练')


def validate_rl_arguments(parser, args):
    args.seq_len = args.max_prompt_length + args.max_new_tokens
    for name in ('epochs', 'batch_size', 'mini_batch_size', 'accumulation_steps', 'max_prompt_length',
                 'max_new_tokens', 'log_interval', 'save_interval', 'update_iters'):
        if getattr(args, name) <= 0:
            parser.error(f'{name} 必须为正整数')
    for name in ('temperature', 'learning_rate', 'grad_clip'):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f'{name} 必须为有限正数')
    if (not math.isfinite(args.weight_decay) or args.weight_decay < 0 or not 0 <= args.warmup_ratio < 1
            or min(args.num_workers, args.debug_interval, args.max_rollouts) < 0):
        parser.error('weight-decay、warmup-ratio 或计数参数无效')


def accumulation_groups(loader, accumulation_steps, device):
    """每次提供一组待累积的微批次，提前统计全卡有效目标数。

    batch_weight = 本微批次目标数 × 卡数 / 全卡目标数。
    DDP 随后平均梯度，结果即全局 token 平均；最后不足一组也适用。
    只预取 CPU 数据，不会把一整组同时放进 GPU。
    """
    iterator = iter(loader)
    while True:
        group = list(islice(iterator, accumulation_steps))
        if not group:
            return
        counts = [int(labels[:, 1:].ne(-100).sum()) for _, labels in group]
        total = torch.tensor(sum(counts), dtype=torch.float64, device=device)
        if dist.is_initialized():
            dist.all_reduce(total)
        if total.item() == 0:
            raise ValueError("本次累积窗口没有有效目标 token")
        yield group, counts, total


@torch.no_grad()
def evaluate_loss(model, loader, device, dtype, max_batches=50):
    """独立验证集的 token 平均 loss，不包含 MoE 辅助损失。"""
    raw = unwrap_model(model)
    was_training = raw.training
    raw.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    try:
        for ids, labels in islice(loader, max_batches):
            ids, labels = ids.to(device), labels.to(device)
            count = labels[:, 1:].ne(-100).sum()
            with amp_context(device, dtype):
                output = raw(ids, attention_mask=ids.ne(raw.config.pad_token_id), labels=labels)
            totals[0] += output.loss.double() * count
            totals[1] += count
        if dist.is_initialized():
            dist.all_reduce(totals)
        if not totals[1].item():
            raise ValueError("验证集没有可计算的目标 token")
        loss = (totals[0] / totals[1]).item()
        return {"val_loss": loss, "perplexity": math.exp(min(loss, 80))}
    finally:
        raw.train(was_training)


def log_metrics(metrics, output_dir, print_log=True):
    """记录 JSONL，同时显示便于阅读的训练日志。"""
    if not is_main_process():
        return
    with (Path(output_dir) / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(metrics) + "\n")
    if print_log:
        speed = metrics['pairs_per_second'] if 'pairs_per_second' in metrics else metrics['tokens_per_second']
        unit = 'pairs/s' if 'pairs_per_second' in metrics else 'tokens/s'
        text = (f"Epoch {metrics['epoch']} | batch {metrics['batch']} | step {metrics['step']} | "
                f"loss {metrics['train_loss']:.4f} | lr {metrics['learning_rate']:.2e} | "
                f"{speed:.0f} {unit}")
        if 'reward_accuracy' in metrics:
            text += f" | accuracy {metrics['reward_accuracy']:.2%} | margin {metrics['reward_margin']:.4f}"
        if "distill_loss" in metrics:
            text += (f" | CE {metrics['ce_loss']:.4f} | KL {metrics['distill_loss']:.4f}"
                     f" | aux {metrics['aux_loss']:.4f}")
        if "val_loss" in metrics:
            text += f" | val_loss {metrics['val_loss']:.4f}"
        if "peak_memory_gib" in metrics:
            text += f" | 显存峰值 {metrics['peak_memory_gib']:.2f} GiB"
        Logger(text)


def save_run_config(output_dir, model_config, args, tokenizer):
    """保存本次参数和 Tokenizer 副本。"""
    if is_main_process():
        output_dir = Path(output_dir)
        tokenizer.save_pretrained(str(output_dir / "tokenizer"))
        (output_dir / "model_config.json").write_text(json.dumps(model_config.to_dict(), indent=2), encoding="utf-8")
        values = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        (output_dir / "run_config.json").write_text(json.dumps(values, indent=2), encoding="utf-8")


class LMForRewardModel:
    """加载本项目 reward_model.pt，供 PPO/GRPO 等调用 get_score(messages, response)。"""
    def __init__(self, model_path, device="cuda", dtype=torch.float16, score_clip=3.0):
        from transformers import PreTrainedTokenizerFast
        from model.model_reward_mingmind import MingMindForRewardModel
        from model.configuration_mingmind import MingMindConfig

        path = Path(model_path).expanduser()
        path = path / 'reward_model.pt' if path.is_dir() else path
        payload = torch.load(path, map_location='cpu', weights_only=True)
        if not isinstance(payload, dict) or payload.get('stage') != 'reward_model':
            raise ValueError('请提供本项目导出的 reward_model.pt，不能用语言模型权重直接评分')
        tokenizer_dir = path.parent / 'tokenizer'
        self.tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)
        token_hash = hashlib.sha256((tokenizer_dir / 'tokenizer.json').read_bytes()).hexdigest()
        template_hash = hashlib.sha256(self.tokenizer.get_chat_template().encode('utf-8')).hexdigest()
        if token_hash != payload.get('tokenizer_sha256') or template_hash != payload.get('chat_template_sha256'):
            raise ValueError('奖励模型的 tokenizer 或对话模板与训练记录不一致')
        self.device = torch.device(device)
        if dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise ValueError('dtype 必须为 torch.float16、torch.bfloat16 或 torch.float32')
        self.model = MingMindForRewardModel(MingMindConfig(**payload['config']))
        self.model.load_state_dict(payload['model'], strict=True)
        self.model = self.model.to(device=self.device, dtype=dtype if self.device.type == 'cuda' else torch.float32).eval()
        self.model.requires_grad_(False)
        self.reward_config = payload['reward_config']
        if score_clip is not None and (not math.isfinite(score_clip) or score_clip <= 0):
            raise ValueError('score_clip 必须为有限正数或 None')
        self.score_clip = score_clip

    @torch.no_grad()
    def get_score(self, messages, response):
        if not isinstance(response, str) or not isinstance(messages, (list, tuple)):
            raise ValueError('messages 必须是历史消息列表，response 必须是文本')
        eval_messages = [dict(message) for message in messages] + [{'role': 'assistant', 'content': response}]
        score = self.model.get_score(self.tokenizer, eval_messages,
                                    max_length=self.reward_config['seq_len'],
                                    max_prompt_length=self.reward_config['max_prompt_length'])
        if not math.isfinite(score):
            raise ValueError('奖励模型输出了非有限分数')
        return max(min(score, self.score_clip), -self.score_clip) if self.score_clip is not None else score
