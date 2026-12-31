"""MingMind Dense/MoE 统一推理：预训练续写和 SFT 多轮对话。

直接运行选择自动测试或手动输入：python inference.py
单条续写：python inference.py --prompt "人工智能是" --max-new-tokens 128
循环推理：python inference.py --loop-steps 2 --loop-layers 6 7 --greedy --mode manual
五组对照：python inference.py --compare-loops --max-new-tokens 96
"""

import argparse
import hashlib
import time
import pickle
from pathlib import Path

import torch
from transformers import PreTrainedTokenizerFast

from model.model_mingmind import MingMindConfig, MingMindForCausalLM
from model.loop_mingmind import LoopConfig
from trainer.trainer_utils import amp_context, get_model_params, setup_seed
from utiles.chat_format import render_chat_prompt

ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = ROOT / "checkpoints/chat/dpo_model.pt"

def resolve_checkpoint_path(path):
    """兼容绝对路径、项目相对路径和 checkpoints 下的训练目录。"""
    path = Path(path).expanduser()
    candidates = ([path] if path.is_absolute() else
                  [Path.cwd() / path, ROOT / path, ROOT / 'checkpoints' / path])
    checked = []
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate.is_dir():
            candidate = candidate / 'latest.pt'
        if candidate not in checked:
            checked.append(candidate)
        if candidate.is_file():
            return candidate
    locations = '\n'.join(f'  {candidate}' for candidate in checked)
    raise FileNotFoundError(f'找不到模型权重，已检查：\n{locations}\n'
                            '本机只能读取本机文件；服务器上的权重请在服务器运行，或先下载到本机。')


def init_model(args):
    """恢复 Dense/MoE 配置及配套词表；完整断点须显式授权反序列化。"""
    args.checkpoint = resolve_checkpoint_path(args.checkpoint)
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=not args.trust_checkpoint)
    except pickle.UnpicklingError as error:
        raise ValueError('完整 latest.pt 含 RNG/优化器对象；仅对自己生成的可信断点加 --trust-checkpoint，'
                         '或使用导出的模型权重') from error
    if not isinstance(checkpoint, dict) or not {'config', 'model'} <= checkpoint.keys():
        raise ValueError('需要本项目包含 config/model 的权重文件')
    config = MingMindConfig(**checkpoint["config"])
    tokenizer_dir = args.tokenizer_dir or args.checkpoint.parent / "tokenizer"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir), local_files_only=True)

    # 同样大小的词表也可能有不同的 token ID，必须核对训练时记录的哈希。
    token_hash = hashlib.sha256((tokenizer_dir / "tokenizer.json").read_bytes()).hexdigest()
    signature = checkpoint.get('signature', {})
    if (checkpoint.get("tokenizer_sha256") or signature.get('tokenizer_sha256')) != token_hash:
        raise ValueError("Tokenizer 与权重不匹配，请使用本次训练保存的 tokenizer 目录")
    special_ids = (tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id)
    if len(tokenizer) != config.vocab_size or special_ids != (
            config.bos_token_id, config.eos_token_id, config.pad_token_id):
        raise ValueError("Tokenizer 词表大小或特殊 token ID 与模型配置不一致")
    if args.context_length > config.max_position_embeddings:
        raise ValueError("context-length 不能超过模型的位置编码容量")

    # 权重导出或完整断点优先使用阶段元数据，兼容旧导出文件的名称。
    stage = checkpoint.get('stage') or signature.get('stage')
    if args.task == 'auto':
        if stage in {'full_sft', 'sft', 'distillation', 'ppo', 'grpo', 'dpo'} or args.checkpoint.name.startswith('full_sft'):
            args.task = 'sft'
        elif stage == 'pretrain' or args.checkpoint.name == 'pretrain_model.pt':
            args.task = 'pretrain'
        else:
            raise ValueError('无法自动判断训练阶段，请指定 --task pretrain 或 --task sft')
    template_hash = checkpoint.get('chat_template_sha256') or signature.get('chat_template_sha256')
    if args.task == 'sft' and template_hash:
        actual_hash = hashlib.sha256(tokenizer.get_chat_template().encode('utf-8')).hexdigest()
        if template_hash != actual_hash:
            raise ValueError('对话模板与 SFT 权重不一致，请使用该次训练保存的 tokenizer')

    model = MingMindForCausalLM(config)
    state = checkpoint["model"]
    if signature.get('stage') == 'ppo':
        state = {key.removeprefix('actor.'): value for key, value in state.items() if key.startswith('actor.')}
    model.load_state_dict(state, strict=True)
    if 'step' in checkpoint:
        print(f"断点更新次数：{checkpoint['step']} | epoch 位置：{checkpoint.get('epoch', '未知')}")
    # latest.pt 可能带数 GB 优化器状态，加载权重后立即释放。
    del checkpoint, state
    model = model.to(args.device).eval()
    print(f"已加载：{args.checkpoint}")
    print(f"参数 {get_model_params(model)['total']:,} | {args.device} | {args.dtype}")
    print(f"{'SFT 对话' if args.task == 'sft' else '预训练续写'}模式 | "
          f"{'MoE' if config.use_moe else 'Dense'} | 上下文预算 {args.context_length} tokens（含输入和生成）")
    return model, tokenizer


def encode_prompt(tokenizer, prompt, args, history=None):
    """SFT 使用训练时同一模板，并留下 assistant 头部等待生成。"""
    if args.task == 'pretrain':
        return [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)
    messages = []
    if args.system is not None:
        messages.append({'role': 'system', 'content': args.system})
    if args.history_turns and history:
        messages.extend(history[-2 * args.history_turns:])
    messages.append({'role': 'user', 'content': prompt})
    rendered = render_chat_prompt(tokenizer, messages, add_generation_prompt=True)
    # 模板已经包含 BOS；不能再次自动添加特殊 token 或在输入末尾补 EOS。
    return tokenizer.encode(rendered, add_special_tokens=False)


def generate_text(model, tokenizer, prompt, args, history=None):
    """编码 → KV Cache 生成 → 遇真实 EOS 停止，只解码新 tokens。"""
    tokens = encode_prompt(tokenizer, prompt, args, history)
    if len(tokens) + args.max_new_tokens > args.context_length:
        raise ValueError(f"输入 {len(tokens)} + 生成预算 {args.max_new_tokens} 超过 "
                         f"{args.context_length}，请缩短输入或调小 --max-new-tokens")
    input_ids = torch.tensor([tokens], dtype=torch.long, device=args.device)

    # 2. 调用我们模型自己的 generate，KV Cache 避免重复计算历史 token。
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    started = time.perf_counter()
    with amp_context(args.device, args.dtype):
        generated_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            do_sample=not args.greedy,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=not args.no_cache,
            loop=getattr(args, 'loop', None),
        )
    if args.device.type == "cuda":
        torch.cuda.synchronize(args.device)
    elapsed = time.perf_counter() - started

    # 3. 去掉 prompt，只返回续写；计时包括首次输入计算和后续生成。
    new_tokens = generated_ids[0, len(tokens):].tolist()
    response = tokenizer.decode(new_tokens, skip_special_tokens=True)
    return response, len(tokens), len(new_tokens), elapsed


def main():
    # ========== 1. 读取参数、固定随机种子、加载模型 ==========
    args = parse_args()
    setup_seed(args.seed)
    model, tokenizer = init_model(args)
    if args.compare_loops:
        from eval_loop import compare_loops
        compare_loops(model, tokenizer, args)
        return
    if args.loop is not None:
        model.requires_grad_(False)
        depth = args.loop.depth(model.config.num_hidden_layers)
        print(f"循环层 {args.loop.layers} | 各执行 {args.loop.steps} 次 | alpha={args.loop.alpha:.4g} | "
              f"执行深度 {depth} | 路由 {args.loop_routing} | KV Cache {not args.no_cache}")

    # ========== 2. 选择自动测试、手动输入，或命令行单条续写 ==========
    prompts = (["你好，请简短介绍一下自己。", "为什么天空是蓝色的？", "计算 17 加 25。", "用 Python 写一个判断偶数的函数。"]
               if args.task == 'sft' else ["人工智能是", "春天来了，", "在学习的过程中，", "The future of technology"])
    mode = args.mode
    if args.prompt is not None:
        prompt_iter = [args.prompt]
    else:
        if mode is None:
            mode = "auto" if input("[0] 自动测试\n[1] 手动输入\n选择：").strip() == "0" else "manual"
        if mode == "auto":
            prompt_iter = prompts
        else:
            print("输入问题进行对话；/clear 清空历史；空行或 /exit 退出。" if args.task == 'sft'
                  else "输入文本让模型续写；空行或 /exit 退出。")
            prompt_iter = iter(lambda: input("输入："), "")

    # ========== 3. 逐条编码 → 生成 → 解码 → 显示结果和速度 ==========
    history = []
    try:
        for prompt in prompt_iter:
            if prompt.strip() == "/exit":
                break
            if prompt.strip() == '/clear' and args.prompt is None and mode == 'manual':
                history.clear()
                print('历史已清空。')
                continue
            # if args.prompt is not None or mode == "auto":
            #     print(f"\n输入：{prompt}")
            try:
                response, input_count, generated_count, elapsed = generate_text(
                    model, tokenizer, prompt, args, history if mode == 'manual' else None)
            except ValueError as error:
                if args.prompt is not None or mode == "auto":
                    raise
                print(f"输入无效：{error}")
                continue
            print(f"{'回答' if args.task == 'sft' else '续写'}：{response}")
            if args.task == 'sft' and mode == 'manual' and args.history_turns:
                history.extend([{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': response}])
                history = history[-2 * args.history_turns:]
            if not args.no_speed:
                print(f"[统计] 输入 {input_count} tokens | 生成 {generated_count} tokens | "
                      f"{elapsed:.2f}s | {generated_count / elapsed:.2f} tokens/s\n")
    except (EOFError, KeyboardInterrupt):
        print("\n已退出。")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                   help="权重文件或训练目录（读取 latest.pt）；相对路径也会从项目和 checkpoints 下查找")
    p.add_argument('--task', choices=('auto', 'pretrain', 'sft'), default='auto', help='默认根据权重阶段判断续写/对话')
    p.add_argument('--trust-checkpoint', action='store_true', help='允许加载自己生成的完整训练断点；不要用于不可信文件')
    p.add_argument('--system', help='SFT 可选 system 消息')
    p.add_argument('--history-turns', type=int, default=0, help='手动 SFT 模式保留多少个完整历史轮次，0 表示每次独立')
    p.add_argument("--tokenizer-dir", type=Path, help="默认使用权重同级的 tokenizer 目录")
    p.add_argument("--mode", choices=("auto", "manual"), help="不指定时交互选择")
    p.add_argument("--prompt", help="单条文本续写，指定后不再询问输入模式")
    p.add_argument("--max-new-tokens", type=int, help="新 token 上限，普通推理默认 2560，五组对照默认 128")
    p.add_argument("--context-length", type=int, default=10240, help="输入加生成的 token 预算，不代表实际长文本能力")
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--greedy", action="store_true", help="每步选择概率最大的 token")
    p.add_argument("--no-cache", action="store_true", help="关闭 KV Cache，用于对比")
    p.add_argument('--loop-steps', type=int, default=1, help='选中层的执行次数，默认 1 关闭循环')
    p.add_argument('--loop-layers', type=int, nargs='+', help='从 1 开始的层号，开启循环时默认 6 7')
    p.add_argument('--loop-alpha', type=float, help='每次残差更新步长，默认 1 / loop-steps')
    p.add_argument('--loop-routing', choices=('fixed', 'dynamic'), default='fixed',
                   help='MoE 层内复用首次 Top-k 专家和权重，或每步重新路由')
    p.add_argument('--compare-loops', action='store_true', help='251M 对话模型五组对照，贪心生成并保存 JSON')
    p.add_argument("--no-speed", action="store_true", help="隐藏生成统计")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), help="CUDA 默认 FP16，CPU 默认 FP32")
    args = p.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 128 if args.compare_loops else 2560
    args.device = torch.device(args.device)
    args.dtype = args.dtype or ("float16" if args.device.type == "cuda" else "float32")
    if args.device.type not in ("cpu", "cuda"):
        p.error("当前脚本支持 cpu 或 cuda 设备")
    if args.device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA 不可用，请使用 --device cpu")
    if args.device.type == "cpu" and args.dtype != "float32":
        p.error("CPU 推理请使用 float32")
    if args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        p.error("当前 GPU 不支持 BF16，2080 Ti 请使用 float16")
    if args.max_new_tokens <= 0 or args.context_length <= args.max_new_tokens:
        p.error("max-new-tokens 必须大于 0，context-length 必须留出至少一个输入 token")
    if not 0 < args.temperature or not 0 < args.top_p <= 1 or args.top_k < 0:
        p.error("temperature 必须为正，top-p 在 (0,1] 内，top-k 不能为负")
    if args.history_turns < 0:
        p.error('history-turns 不能为负')
    if args.compare_loops and (args.prompt is not None or args.mode or args.loop_steps != 1
                               or args.loop_layers or args.loop_alpha is not None):
        p.error('--compare-loops 使用固定问题和五组配置，请勿同时指定单次推理参数')
    if args.loop_steps == 1 and (args.loop_layers or args.loop_alpha is not None):
        p.error('指定循环层或步长时请同时指定 --loop-steps 2 或更大值')
    args.loop = None
    if args.loop_steps != 1:
        try:
            args.loop = LoopConfig(layers=args.loop_layers or (6, 7), steps=args.loop_steps,
                                   alpha=args.loop_alpha, fixed_routing=args.loop_routing == 'fixed')
        except ValueError as error:
            p.error(str(error))
    return args


if __name__ == "__main__":
    main()
