"""明思网页：静态聊天界面和同源的流式模型接口。

先运行 serve_api.py，再运行本文件。本机默认地址为 http://127.0.0.1:8501。
Linux 默认提供 .runtime/web.sock，可用 --no-uds 关闭。
模型连接沿用 MINGMIND_API_BASE、MINGMIND_API_MODEL、MINGMIND_API_KEY。
"""

import argparse
from contextlib import asynccontextmanager
import errno
import json
import os
from pathlib import Path
import socket
import stat

import anyio
import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field
from starlette.background import BackgroundTask
from typing import Literal


ROOT = Path(__file__).resolve().parents[1]
WEB = Path(__file__).resolve().parent / 'web'


class ChatMessage(BaseModel):
    role: Literal['system', 'user', 'assistant']
    content: str = Field(min_length=1, max_length=32000)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')

    messages: list[ChatMessage] = Field(min_length=1, max_length=25)
    model: str = 'mingmind-local:latest'
    stream: Literal[True] = True
    max_tokens: int = Field(default=1024, ge=1, le=2048, strict=True)
    temperature: float = Field(default=0.8, ge=0, le=1.5, allow_inf_nan=False)
    top_p: float = Field(default=0.8, gt=0, le=1, allow_inf_nan=False)


def api_error(message, status=503):
    return JSONResponse(status_code=status, content={'error': {'message': message}})


def create_app(api_base=None, model=None):
    """连接固定的服务端模型地址，浏览器不接触 API 密钥和内部地址。"""
    api_base = (api_base or os.environ.get('MINGMIND_API_BASE',
                                         'http://127.0.0.1:11434/v1')).rstrip('/') + '/'
    model = model or os.environ.get('MINGMIND_API_MODEL', 'mingmind-local:latest')
    api_key = os.environ.get('MINGMIND_API_KEY') or 'mingmind-local'

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(
            base_url=api_base, headers={'Authorization': 'Bearer ' + api_key},
            timeout=httpx.Timeout(300, connect=5, pool=5), trust_env=False,
            limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
        ) as client:
            app.state.model_client = client
            yield

    app = FastAPI(title='明思 · MingMind', lifespan=lifespan,
                  docs_url=None, redoc_url=None, openapi_url=None)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, error):
        return api_error('请求参数不正确，请检查输入内容和生成设置。', 400)

    @app.get('/health')
    async def health():
        return {'status': 'ready', 'service': 'mingmind-web'}

    @app.get('/api/config')
    async def config():
        return {'name': '明思', 'model': model, 'max_tokens': 2048}

    @app.get('/api/health')
    async def model_health(request: Request):
        try:
            response = await request.app.state.model_client.get('models', timeout=5)
            response.raise_for_status()
            available = [item['id'] for item in response.json().get('data', [])]
            if model not in available:
                raise ValueError('模型 ID 不匹配')
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return JSONResponse(status_code=503, content={
                'status': 'offline', 'message': '模型暂未连接，请稍后重试。'})
        return {'status': 'ready', 'model': model}

    @app.post('/api/chat')
    async def chat(body: ChatRequest, request: Request):
        if body.model != model or body.messages[-1].role != 'user':
            return api_error('请使用当前模型，并以用户问题结束对话。', 400)
        if sum(len(message.content) for message in body.messages) > 64000:
            return api_error('对话内容过长，请新建对话或缩短输入。', 400)
        client = request.app.state.model_client
        try:
            upstream = await client.send(client.build_request(
                'POST', 'chat/completions', json=body.model_dump()), stream=True)
        except httpx.HTTPError:
            return api_error('模型服务暂时无法连接，请稍后重试。')

        if not upstream.is_success:
            try:
                await upstream.aread()
                detail = upstream.json().get('error', {})
                message = detail.get('message') if isinstance(detail, dict) else str(detail)
            except (ValueError, httpx.HTTPError, AttributeError):
                message = None
            finally:
                await upstream.aclose()
            return api_error(message or '模型暂时无法完成请求，请稍后重试。', upstream.status_code)

        async def stream_reply():
            try:
                async for data in upstream.aiter_bytes():
                    if await request.is_disconnected():
                        break
                    yield data
            except httpx.HTTPError:
                error = {'error': {'message': '回答连接中断，请重试。'}}
                yield 'data: ' + json.dumps(error, ensure_ascii=False) + '\n\n'
                yield 'data: [DONE]\n\n'
            finally:
                # 浏览器停止生成时也关闭上游，使模型 API 及时释放当前生成。
                with anyio.CancelScope(shield=True):
                    await upstream.aclose()

        return StreamingResponse(
            stream_reply(), media_type='text/event-stream',
            headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'},
            background=BackgroundTask(upstream.aclose),
        )

    @app.get('/')
    async def index():
        return FileResponse(WEB / 'index.html', headers={'Cache-Control': 'no-cache'})

    app.mount('/static', StaticFiles(directory=WEB), name='static')
    return app


def unix_listener(path):
    """只清理本账号遗留的失效 socket，保留仍在运行的实例。"""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    if path.exists():
        metadata = path.lstat()
        if not stat.S_ISSOCK(metadata.st_mode) or metadata.st_uid != os.getuid():
            raise RuntimeError(f'无法使用该 socket 路径：{path}')
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.settimeout(1)
            try:
                probe.connect(str(path))
            except OSError as error:
                if error.errno != errno.ECONNREFUSED:
                    raise
            else:
                raise RuntimeError('网页已经运行，请先停止旧实例。')
        if path.lstat().st_ino != metadata.st_ino:
            raise RuntimeError('socket 状态发生变化，请重新运行。')
        path.unlink()

    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind(str(path))
        os.chmod(path, 0o600)
        listener.listen(2048)
    except BaseException:
        listener.close()
        raise
    return listener


def main():
    # ========== 1. 读取连接和监听参数 ==========
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8501)
    parser.add_argument('--uds', type=Path,
                        default=ROOT / '.runtime/web.sock' if os.name != 'nt' else None)
    parser.add_argument('--no-uds', action='store_const', const=None, dest='uds')
    parser.add_argument('--api-base')
    parser.add_argument('--model')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error('端口须在 [1,65535] 内')

    # ========== 2. 建立本机入口，Linux 额外提供 Nginx 的共享 socket ==========
    listeners = []
    socket_inode = None
    try:
        family = socket.AF_INET6 if ':' in args.host else socket.AF_INET
        listeners.append(socket.create_server((args.host, args.port), family=family))
        if args.uds is not None:
            if os.name == 'nt':
                parser.error('Windows 调试请使用 TCP 端口，不设置 --uds')
            listeners.append(unix_listener(args.uds))
            socket_inode = args.uds.stat().st_ino
        print(f'本机网页：http://{args.host}:{args.port}', flush=True)
        if args.uds:
            print('已启用 Unix socket，可连接到本机反向代理。', flush=True)
        print('按 Ctrl+C 或 PyCharm 停止按钮结束网页进程。', flush=True)

        # ========== 3. 运行网页；模型 API 由 serve_api.py 独立管理 ==========
        server = uvicorn.Server(uvicorn.Config(
            create_app(args.api_base, args.model), timeout_graceful_shutdown=5))
        server.run(sockets=listeners)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f'网页启动失败：{error}\n')
    finally:
        for listener in listeners:
            listener.close()
        if socket_inode is not None and args.uds.exists() and args.uds.stat().st_ino == socket_inode:
            args.uds.unlink()


if __name__ == '__main__':
    main()
