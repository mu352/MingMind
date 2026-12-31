"""Render the same structured SFT messages with rich or content-only templates."""
from functools import lru_cache
import json

from jinja2 import Environment, nodes


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


@lru_cache(maxsize=16)
def template_fields(template):
    """Find message field reads and the optional global tools variable in Jinja."""
    tree = Environment().parse(template)
    fields = set()
    for item in tree.find_all(nodes.Getitem):
        if isinstance(item.arg, nodes.Const) and isinstance(item.arg.value, str):
            fields.add(item.arg.value)
    for call in tree.find_all(nodes.Call):
        if (isinstance(call.node, nodes.Getattr) and call.node.attr == 'get'
                and call.args and isinstance(call.args[0], nodes.Const)):
            fields.add(call.args[0].value)
    for item in tree.find_all(nodes.Getattr):
        fields.add(item.attr)
    uses_tools = any(item.name == 'tools' for item in tree.find_all(nodes.Name))
    return frozenset(fields), uses_tools


def decode_list(value, field):
    if isinstance(value, str):
        value = json.loads(value)
    if value is not None and not isinstance(value, list):
        raise ValueError(f'{field} must be a list or a JSON-encoded list')
    return value


def prepare_chat_messages(conversations, template):
    """Decode JSON list fields and adapt metadata only when a template omits it.

    Stored records are never mutated. The content-only template receives the
    reasoning/call/result wrappers in content; rich templates receive fields.
    """
    fields, uses_tools = template_fields(template)
    messages = []
    tools = None
    for original in conversations:
        message = dict(original)
        role = message.get('role')
        if role not in {'system', 'user', 'assistant', 'tool'}:
            raise ValueError(f'Unsupported conversation role: {role!r}')
        content = message.get('content')
        if content is None:
            content = ''
        if not isinstance(content, str):
            raise ValueError('message content must be text or null')
        if role == 'system' and message.get('tools'):
            definitions = decode_list(message['tools'], 'tools')
            if tools is not None and tools != definitions:
                raise ValueError('Conflicting tools definitions in one conversation')
            tools = definitions
        if role == 'assistant':
            reasoning = message.get('reasoning_content')
            if reasoning is not None and not isinstance(reasoning, str):
                raise ValueError('reasoning_content must be text or null')
            calls = decode_list(message.get('tool_calls'), 'tool_calls')
            if calls is not None:
                if not all(isinstance(call, dict) for call in calls):
                    raise ValueError('Each tool call must be an object')
                message['tool_calls'] = calls
            if reasoning and 'reasoning_content' not in fields:
                content = '<think>\n' + reasoning + '\n</think>\n\n' + content
            if calls and 'tool_calls' not in fields:
                content += ''.join('<tool_call>\n' + json_text(call) + '\n</tool_call>\n' for call in calls)
        elif role == 'tool' and 'tool_call_id' not in fields:
            content = '<tool_response>\n' + json_text({'id': message.get('tool_call_id'), 'result': content}) + '\n</tool_response>'
        message['content'] = content
        messages.append(message)
    if tools and not uses_tools:
        messages.insert(0, {'role': 'system', 'content':
                           '可用工具：\n' + json_text(tools) +
                           '\n调用工具时输出 <tool_call> 包裹的调用 JSON，结果由 tool 消息提供。'})
    return messages, tools


def render_chat_prompt(tokenizer, conversations, add_generation_prompt=False):
    template = tokenizer.get_chat_template()
    messages, tools = prepare_chat_messages(conversations, template)
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt, tools=tools)
