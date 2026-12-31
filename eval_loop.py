"""五组循环推理小实验。运行 python inference.py --compare-loops --max-new-tokens 96。"""

import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
from torch.nn import functional as F

from model.loop_mingmind import LoopConfig
from trainer.trainer_utils import amp_context
from utiles.chat_format import render_chat_prompt


# 手写短答案只用于观察条件困惑度，不代表通用评测集。
REFERENCES = [
    ('水的化学式是什么？', '水的化学式是 H₂O。'),
    ('一米等于多少厘米？', '一米等于100厘米。'),
    ('用一句话解释光合作用。', '植物利用光能，把二氧化碳和水转化为有机物，并释放氧气。'),
    ('为什么冰能浮在水面上？', '因为冰的密度比液态水小。'),
    ('把“早上好”翻译成英文。', 'Good morning!'),
    ('请用更礼貌的方式表达“把文件给我”。', '请把文件发给我，谢谢。'),
    ('在 Python 中如何获取列表的长度？', '可以使用内置函数 len()。'),
    ('圆的面积怎么计算？', '圆的面积等于圆周率乘以半径的平方。'),
    ('什么是数控机床？', '数控机床是通过数字控制系统自动完成加工的机床。'),
    ('什么是尺寸公差？', '尺寸公差是最大极限尺寸与最小极限尺寸之差。'),
    ('生产线上为什么要做质量检测？', '为了及时发现缺陷，减少不合格品流入下一道工序。'),
    ('请解释机器学习中的过拟合。', '过拟合是指模型在训练数据上表现很好，但在新数据上表现较差。'),
]
PROMPTS = ['请用一句话介绍你自己。', '仓库有12盒螺钉，每盒3颗，用掉7颗，还剩多少颗？',
           '小李比小王高，小王比小张高，谁最矮？请说明理由。', '用两句话解释数控机床的工作原理。']


def choice_tasks():
    """加减法答案 0～9 各出现 11 次。顺序推理题交换前提和结论方向，正反各半。"""
    math_cases, logic_cases = [], []
    for a in range(10):
        for b in range(10 - a):
            math_cases.append((f'{a} + {b} 等于几？只回答一个数字。', str(a + b)))
            math_cases.append((f'{a + b} - {b} 等于几？只回答一个数字。', str(a)))
    for a, b, c in [('小明', '小华', '小林'), ('甲', '乙', '丙'), ('小王', '小张', '小李'), ('小红', '小雪', '小雨')]:
        for word in ('高', '重', '快'):
            first, second = f'{a}比{b}{word}', f'{b}比{c}{word}'
            for facts in (f'{first}，{second}', f'{second}，{first}'):
                for x, y, answer in [(a, c, '是'), (c, a, '否')]:
                    logic_cases.append((f'{facts}。{x}比{y}{word}吗？只回答是或否。', answer))
    return [('math', '0123456789', math_cases), ('logic', '是否', logic_cases)]


def prompt_ids(tokenizer, question, args):
    messages = [{'role': 'system', 'content': args.system}] if args.system is not None else []
    messages.append({'role': 'user', 'content': question})
    text = render_chat_prompt(tokenizer, messages, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def score_choices(model, tokenizer, args, loop, choices, cases):
    """只在给定的候选 token 中取最大 logit，不把自由生成的文字解析为选项。"""
    options = [tokenizer.encode(choice, add_special_tokens=False) for choice in choices]
    if any(len(ids) != 1 for ids in options) or len({ids[0] for ids in options}) != len(options):
        raise ValueError('对照实验要求候选答案是不同的单个 token')
    option_ids = [ids[0] for ids in options]
    predictions = []
    for start in range(0, len(cases), 16):
        rows = [prompt_ids(tokenizer, q, args) for q, _ in cases[start:start + 16]]
        width = max(map(len, rows))
        if width + 1 > args.context_length:
            raise ValueError('选择题超出上下文预算')
        padded = [[tokenizer.pad_token_id] * (width - len(row)) + row for row in rows]
        inputs = torch.tensor(padded, device=args.device)
        mask = inputs.ne(tokenizer.pad_token_id)
        out = model(inputs, attention_mask=mask, logits_to_keep=1, loop=loop)
        indices = out.logits[:, -1, option_ids].argmax(-1).tolist()
        predictions.extend(choices[i] for i in indices)
    hits = sum(p == gold for p, (_, gold) in zip(predictions, cases))
    return dict(correct=hits, total=len(cases), predictions=predictions)


def answer_ppl(model, tokenizer, args, loop):
    """只统计参考回答的 token，对所有样本按回答 token 数加权，不计提示词和 EOS。"""
    nll, count = 0.0, 0
    for question, answer in REFERENCES:
        prefix = prompt_ids(tokenizer, question, args)
        target = tokenizer.encode(answer, add_special_tokens=False)
        if len(prefix) + len(target) > args.context_length:
            raise ValueError('参考问答超出上下文预算')
        ids = torch.tensor([prefix + target], device=args.device)
        logits = model(ids[:, :-1], logits_to_keep=len(target), loop=loop).logits[0]
        nll += F.cross_entropy(logits.float(), ids[0, len(prefix):], reduction='sum').item()
        count += len(target)
    return math.exp(nll / count), count


def generate_samples(model, tokenizer, args, loop):
    """单条贪心生成。速度包括提示词处理，重复率按每条输出中的重复四元组统计。"""
    samples = []
    total_grams = repeated = 0
    for question in PROMPTS:
        ids = prompt_ids(tokenizer, question, args)
        if len(ids) + args.max_new_tokens > args.context_length:
            raise ValueError('自由生成超出上下文预算，请调小 --max-new-tokens')
        inputs = torch.tensor([ids], device=args.device)
        if args.device.type == 'cuda':
            torch.cuda.synchronize(args.device)
        start = time.perf_counter()
        result = model.generate(inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                use_cache=not args.no_cache, loop=loop, eos_token_id=tokenizer.eos_token_id)
        if args.device.type == 'cuda':
            torch.cuda.synchronize(args.device)
        seconds = time.perf_counter() - start
        output = result[0, len(ids):].tolist()
        ended = output[-1] == tokenizer.eos_token_id
        tokens = output[:-1] if ended else output
        grams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
        repeated += len(grams) - len(set(grams))
        total_grams += len(grams)
        samples.append(dict(question=question, answer=tokenizer.decode(tokens, skip_special_tokens=True),
                            token_ids=output, seconds=seconds, finish='eos' if ended else 'length'))
    speed = sum(len(s['token_ids']) for s in samples) / sum(s['seconds'] for s in samples)
    return samples, speed, repeated / total_grams if total_grams else None


@torch.inference_mode()
def compare_loops(model, tokenizer, args):
    if model.config.num_hidden_layers != 12 or args.task != 'sft':
        raise ValueError('五组对照使用 12 层对话模型，其他模型请用 --loop-layers 自定义层号')
    model.requires_grad_(False)
    tasks = choice_tasks()
    variants = [((), 1), ((6, 7), 2), ((5, 6, 7, 8), 2), ((6, 7), 3), (tuple(range(1, 13)), 2)]
    report = dict(checkpoint=str(args.checkpoint), device=str(args.device), dtype=args.dtype, seed=args.seed,
                  gpu=torch.cuda.get_device_name(args.device) if args.device.type == 'cuda' else None,
                  routing=args.loop_routing, use_cache=not args.no_cache, max_new_tokens=args.max_new_tokens,
                  system=args.system, decoding='greedy', references=REFERENCES, tasks=tasks, results=[])
    folder = Path(__file__).resolve().parent / '.server_training'
    folder.mkdir(exist_ok=True)
    path = folder / f"loop_eval_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    print(f'五组贪心对照，路由 {args.loop_routing}，结果保存至 {path}', flush=True)
    for layers, steps in variants:
        loop = LoopConfig(layers, steps, fixed_routing=args.loop_routing == 'fixed') if layers else None
        depth = loop.depth(12) if loop else 12
        name = f'L{layers[0]}-{layers[-1]} x{steps}' if layers else 'baseline'
        row = dict(name=name, layers=layers, steps=steps, alpha=loop.alpha if loop else 1, depth=depth)
        with amp_context(args.device, args.dtype):
            for task, choices, cases in tasks:
                row[task] = score_choices(model, tokenizer, args, loop, choices, cases)
            row['ppl'], row['ppl_tokens'] = answer_ppl(model, tokenizer, args, loop)
            # 每组都先预热一次增量解码，排除首次初始化开销。
            warmup = torch.tensor([prompt_ids(tokenizer, '你好', args)], device=args.device)
            model.generate(warmup, max_new_tokens=2, do_sample=False, use_cache=not args.no_cache, loop=loop)
            row['samples'], row['tokens_per_second'], row['repeat_4'] = generate_samples(model, tokenizer, args, loop)
        report['results'].append(row)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        repeat = f"{row['repeat_4']:.2%}" if row['repeat_4'] is not None else '无四元组'
        print(f"{name:12} | PPL {row['ppl']:.3f} | 算术 {row['math']['correct']}/{row['math']['total']} | "
              f"逻辑 {row['logic']['correct']}/{row['logic']['total']} | 重复 {repeat} | "
              f"{row['tokens_per_second']:.2f} tokens/s", flush=True)
    return path
