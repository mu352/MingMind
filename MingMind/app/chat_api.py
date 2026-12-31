"""MingMind 交互式 API 客户端，连接提供 /v1/chat/completions 的模型服务。

交互对话：python app/chat_api.py --model mingmind-local:latest --history-turns 3
单条提问：python app/chat_api.py --prompt "你好" --no-stream
服务地址、模型 ID 分别支持 MINGMIND_API_BASE、MINGMIND_API_MODEL 环境变量。
"""

import argparse
import math
import os
import sys

from openai import APIConnectionError, APIError, OpenAI


def build_messages(query, history, history_turns, system=None):
    """保留完整问答轮次，system 和当前问题始终携带。"""
    messages = []
    if system is not None:
        messages.append({'role': 'system', 'content': system})
    if history_turns:
        messages.extend(dict(message) for message in history[-2 * history_turns:])
    messages.append({'role': 'user', 'content': query})
    return messages


def chat_once(client, messages, args):
    """请求一次回答，显示流式文本或完整文本，返回用于下一轮的回答正文。"""
    response = client.chat.completions.create(
        model=args.model,
        messages=messages,
        stream=args.stream,
        temperature=args.temperature,
        max_tokens=args.max_new_tokens,
        top_p=args.top_p,
    )
    pieces = []
    thinking = answering = False
    try:
        if args.stream:
            # 某些服务在末尾发送只有 usage 的事件，该事件没有 choices。
            def stream_parts():
                for chunk in response:
                    error = getattr(chunk, 'error', None)
                    if error:
                        message = error.get('message', str(error)) if isinstance(error, dict) else str(error)
                        raise ValueError(message)
                    if chunk.choices:
                        yield chunk.choices[0].delta
            parts = stream_parts()
        else:
            if not response.choices:
                raise ValueError('服务没有返回 choices')
            parts = [response.choices[0].message]
        for part in parts:
            reasoning = getattr(part, 'reasoning_content', None) or ''
            content = part.content or ''
            if reasoning:
                if not thinking:
                    print('思考：', end='', flush=True)
                    thinking = True
                print(reasoning, end='', flush=True)
            if content:
                if not answering:
                    if thinking:
                        print()
                    print('回答：', end='', flush=True)
                    answering = True
                print(content, end='', flush=True)
                pieces.append(content)
    finally:
        if args.stream:
            response.close()
        if thinking or answering:
            print()
    answer = ''.join(pieces)
    if not answer:
        raise ValueError('服务未返回回答正文，请检查生成预算和服务端输出')
    return answer


def main():
    # ========== 1. 读取服务地址、模型和对话参数 ==========
    args = parse_args()
    api_key = os.environ.get('MINGMIND_API_KEY') or 'mingmind-local'
    history = []
    if args.prompt is None:
        print(f'MingMind API | {args.base_url} | 模型 {args.model}')
        print('输入问题进行对话；/clear 清空历史；空行或 /exit 退出。')

    # ========== 2. 建立连接，逐轮请求回答 ==========
    # 创建一个专门用于发送模型 API 请求的对象。
    with OpenAI(api_key=api_key, base_url=args.base_url, timeout=args.timeout) as client:   # with为上下文管理，负责在代码块执行结束后自动关闭客户端所管理的网络资源，即使程序运行过程中发生异常，也能够执行资源清理。
        try:
            prompt_iter = [args.prompt] if args.prompt is not None else iter(lambda: input('输入：'), '')  # 迭代器用于循环持续输入
            for query in prompt_iter:
                if query.strip() == '/exit' and args.prompt is None:
                    break
                if query.strip() == '/clear' and args.prompt is None:
                    history.clear()
                    print('历史已清空。')
                    continue
                if not query.strip():
                    continue
                messages = build_messages(query, history, args.history_turns, args.system)
                try:
                    answer = chat_once(client, messages, args)
                except APIConnectionError:
                    print(f'连接失败，请检查模型服务是否已启动及地址是否正确：{args.base_url}', file=sys.stderr)
                    if args.prompt is not None:
                        return 1
                    continue
                except (APIError, ValueError) as error:
                    print(f'请求失败：{error}', file=sys.stderr)
                    if args.prompt is not None:
                        return 1
                    continue

                # ========== 3. 请求成功后保存完整问答，限制本地历史长度 ==========
                if args.history_turns:
                    history.extend([{'role': 'user', 'content': query}, {'role': 'assistant', 'content': answer}])
                    history = history[-2 * args.history_turns:]
        except (EOFError, KeyboardInterrupt):
            print('\n已退出。')
    return 0


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--base-url', default=os.environ.get('MINGMIND_API_BASE', 'http://127.0.0.1:11434/v1'),
                   help='OpenAI 兼容服务的地址，包含 /v1')
    p.add_argument('--model', default=os.environ.get('MINGMIND_API_MODEL', 'mingmind-local:latest'),
                   help='服务端实际发布的模型 ID')
    p.add_argument('--prompt', help='单条提问，完成后退出')
    p.add_argument('--system', help='可选 system 消息')
    p.add_argument('--history-turns', type=int, default=0, help='保留多少个完整问答轮次，0 为每次独立')
    p.add_argument('--stream', action=argparse.BooleanOptionalAction, default=True, help='逐段显示服务返回的文本')
    p.add_argument('--max-new-tokens', type=int, default=2048, help='传给服务端的 max_tokens')
    p.add_argument('--temperature', type=float, default=0.8)
    p.add_argument('--top-p', type=float, default=0.8)
    p.add_argument('--timeout', type=float, default=120, help='每次请求的超时秒数')
    args = p.parse_args()
    if not args.base_url.strip() or not args.model.strip():
        p.error('base-url 和 model 不能为空')
    if args.history_turns < 0 or args.max_new_tokens <= 0:
        p.error('history-turns 不能为负，max-new-tokens 必须为正整数')
    if (not math.isfinite(args.temperature) or args.temperature < 0
            or not 0 < args.top_p <= 1 or not math.isfinite(args.timeout) or args.timeout <= 0):
        p.error('temperature 必须为有限非负数，top-p 在 (0,1] 内，timeout 必须为有限正数')
    return args


if __name__ == '__main__':
    sys.exit(main())
