"""使用 FastAPI 加载 MingMind 原生权重，提供 OpenAI 格式的聊天接口。

python app/serve_api.py --checkpoint checkpoints/your_dpo/dpo_model.pt --device cuda:1
服务就绪后运行 python app/chat_api.py。
终端按 Ctrl+C 停止服务，PyCharm 使用红色停止按钮。
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import argparse
import asyncio
import json
import logging
import math
import queue
import threading
import time
import uuid

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from inference import init_model
from trainer.trainer_utils import amp_context
from utiles.chat_format import render_chat_prompt


def create_app(model, tokenizer, args):
    app = FastAPI(title='MingMind API', version='1.0')      # 创建一个 Web 应用对象，后续所有接口都注册在这个对象上。
    generation_lock = threading.Lock()      # 线程锁用于控制多个用户同时访问模型时的推理顺序。
    logger = logging.getLogger(__name__)

    @app.get('/health')     # 检查服务状态
    def health():
        return {'status': 'ready', 'model': args.model}

    @app.get('/v1/models')      # 获取模型信息
    def models():
        return {'object': 'list', 'data': [{'id': args.model, 'object': 'model', 'owned_by': 'mingmind'}]}

    @app.post('/v1/chat/completions')       # 采用了 OpenAI 风格的接口格式进行模型推理
    async def completions(request: Request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError('请求正文必须是 JSON 对象')
            if body.get('model') != args.model:
                raise ValueError(f'请使用模型 ID {args.model}')
            messages = body.get('messages')
            if not isinstance(messages, list) or not messages:
                raise ValueError('messages 必须是非空消息列表')
            for message in messages:
                if (not isinstance(message, dict) or message.get('role') not in {'system', 'user', 'assistant'}
                        or not isinstance(message.get('content'), str)):
                    raise ValueError('当前接口接收 system/user/assistant 的文本消息')
            if messages[-1]['role'] != 'user':
                raise ValueError('最后一条消息应为当前 user 问题')
            if body.get('n', 1) != 1 or body.get('tools') or body.get('stop'):
                raise ValueError('当前接口每次生成一个文本回答，结束标记由模型 EOS 控制')
            limit = body.get('max_tokens', body.get('max_completion_tokens', args.max_new_tokens))
            temperature = body.get('temperature', .8)
            top_p = body.get('top_p', .8)
            stream = body.get('stream', False)
            if type(limit) is not int or not 0 < limit <= args.max_new_tokens:
                raise ValueError(f'max_tokens 必须在 [1, {args.max_new_tokens}] 内')
            for name, value in [('temperature', temperature), ('top_p', top_p)]:
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError(f'{name} 必须是有限数值')
            if temperature < 0 or not 0 < top_p <= 1 or type(stream) is not bool:
                raise ValueError('temperature 须非负，top_p 在 (0,1] 内，stream 须为布尔值')
            prompt = render_chat_prompt(tokenizer, messages, add_generation_prompt=True)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            if len(ids) + limit > args.context_length:
                raise ValueError(f'输入 {len(ids)} + 生成 {limit} 超过上下文预算 {args.context_length}')
        except (ValueError, TypeError, KeyError) as error:
            return JSONResponse(status_code=400, content={
                'error': {'message': str(error), 'type': 'invalid_request_error'}})

        completion_id = 'chatcmpl-' + uuid.uuid4().hex
        created = int(time.time())
        events = queue.Queue()      # 这是一个线程安全的先进先出队列；它负责在模型推理线程与 FastAPI 网络处理逻辑之间传递数据。模型生成一部分内容，就将它放入队列。FastAPI 从队列中取出这些内容，再发送给网页。
        cancelled = threading.Event()   # False; 线程之间共享的停止信号。当用户点击网页上的停止生成按钮，或者网络连接断开时，服务端可以执行 cancelled.set() # True
        # 模型推理线程检测到这个信号后，就可以终止当前生成过程，释放 GPU 给其他请求使用。

        def generate():     # 执行模型推理
            tokens = []
            emitted = ''

            def receive(token):     # 回调函数用来将每次模型生成的 token 拿出来，用于支持流式返回
                nonlocal emitted
                if cancelled.is_set():
                    raise InterruptedError('客户端已断开')
                tokens.append(token[0, 0].item())   # [batch_size, 1]
                text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)   # 每一次都会解码目前已经生成的全部 Token。
                # UTF-8 字符可能跨多个 token，暂存尚未解码完整的尾部。
                text = text.rstrip('\ufffd')
                if text.startswith(emitted) and len(text) > len(emitted):
                    events.put(('text', text[len(emitted):]))
                    emitted = text

            try:
                with generation_lock:
                    if cancelled.is_set():
                        return
                    inputs = torch.tensor([ids], dtype=torch.long, device=args.device)
                    with amp_context(args.device, args.dtype):      # 根据配置启用相应的自动混合精度计算。
                        output = model.generate(
                            inputs, max_new_tokens=limit, temperature=temperature or 1.0,
                            top_p=top_p, top_k=50, do_sample=temperature > 0,
                            eos_token_id=tokenizer.eos_token_id, token_callback=receive,
                        )   # 通过 token_callback=receive 回调函数将模型每次生成 token 交给 API 从而实现流式推理
                    text = tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    if text.startswith(emitted) and len(text) > len(emitted):
                        events.put(('text', text[len(emitted):]))
                    reason = 'stop' if output[0, -1].item() == tokenizer.eos_token_id else 'length'
                    events.put(('done', (text, reason, len(tokens))))  # 通知 FastAPI，当前模型已经完成回答。
            except InterruptedError:
                pass
            except Exception:
                logger.exception('MingMind 生成失败')
                events.put(('error', '模型生成失败，请检查服务日志'))

        def chunk(delta, finish=None):
            # 负责将模型的文字封装成 OpenAI 风格的流式响应格式。
            return {'id': completion_id, 'object': 'chat.completion.chunk', 'created': created,
                    'model': args.model, 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]}

        def sse(value):
            # 它允许服务器在同一个 HTTP 响应中持续向客户端发送多段数据。
            return 'data: ' + json.dumps(value, ensure_ascii=False) + '\n\n'

        async def next_event():
            """等待 GPU 线程的输出，同时允许处理其他请求和客户端断开。"""
            while True:
                if await request.is_disconnected():
                    cancelled.set()
                    return 'cancelled', None
                try:
                    return events.get_nowait()
                except queue.Empty:
                    await asyncio.sleep(.02)

        worker = threading.Thread(target=generate, daemon=True)     # 启动了前面定义的 generate() 函数。
        worker.start()
        if stream:      # 实现网页逐字显示
            async def stream_events():
                try:
                    yield sse(chunk({'role': 'assistant', 'content': ''}))
                    while True:
                        kind, value = await next_event()    # 从中拿到对应的同肯数据
                        if kind == 'cancelled':
                            return
                        if kind == 'text':
                            # 通过see和chunk包装token返回，网页每收到一段数据，就将其追加到当前回答中。
                            yield sse(chunk({'content': value}))  # yield 可以在返回一部分数据之后保留当前函数的执行状态，在下一次迭代时继续执行。
                        elif kind == 'done':
                            yield sse(chunk({}, value[1]))
                            break
                        else:
                            yield sse({'error': {'message': value, 'type': 'server_error'}})
                            break
                    yield 'data: [DONE]\n\n'
                finally:
                    cancelled.set()
            return StreamingResponse(       # 将前面定义的异步生成器转换成 HTTP 流式响应。
                stream_events(), media_type='text/event-stream',
                headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
                background=BackgroundTask(cancelled.set),
            )

        # 当 stream=Flase 时服务依然通过相同的模型生成过程产生 Token，但会等待整个回答生成完毕，最后一次性返回完整结果。
        while True:
            kind, value = await next_event()
            if kind == 'cancelled':
                return JSONResponse(status_code=499, content={
                    'error': {'message': '客户端已断开', 'type': 'client_disconnected'}})
            if kind == 'done':
                text, reason, token_count = value
                return {
                    'id': completion_id, 'object': 'chat.completion', 'created': created, 'model': args.model,
                    'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text},
                                 'finish_reason': reason}],
                    'usage': {'prompt_tokens': len(ids), 'completion_tokens': token_count,
                              'total_tokens': len(ids) + token_count},
                }
            if kind == 'error':
                return JSONResponse(status_code=500, content={
                    'error': {'message': value, 'type': 'server_error'}})
    return app


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', type=Path,
                   default=ROOT / 'checkpoints/chat/dpo_model.pt')
    p.add_argument('--tokenizer-dir', type=Path)
    p.add_argument('--trust-checkpoint', action='store_true')
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', choices=('float16', 'bfloat16', 'float32'))
    p.add_argument('--context-length', type=int, default=4096)
    p.add_argument('--max-new-tokens', type=int, default=2048)
    p.add_argument('--model', default='mingmind-local:latest')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=11434)
    args = p.parse_args()
    args.task = 'sft'
    args.device = torch.device(args.device)
    args.dtype = args.dtype or ('float16' if args.device.type == 'cuda' else 'float32')
    if not 0 < args.max_new_tokens < args.context_length or not 1 <= args.port <= 65535:
        p.error('生成预算须为正数且小于上下文预算，端口须在 [1,65535] 内')
    if args.device.type not in {'cpu', 'cuda'} or args.device.type == 'cuda' and not torch.cuda.is_available():
        p.error('请使用可用的 cpu 或 cuda 设备')
    if args.device.type == 'cpu' and args.dtype != 'float32':
        p.error('CPU 请使用 float32')
    if args.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        p.error('当前设备不支持 bfloat16')
    return args


if __name__ == '__main__':
    # ========== 1. 加载权重和配套 Tokenizer ==========
    options = parse_args()
    policy, tokenizer = init_model(options)
    # ========== 2. 启动 API，所有请求共用同一份模型 ==========
    print('服务就绪后可运行 chat_api.py；按 Ctrl+C 停止当前服务。', flush=True)
    uvicorn.run(create_app(policy, tokenizer, options), host=options.host, port=options.port,
                timeout_graceful_shutdown=5)
