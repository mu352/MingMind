/* 同源聊天接口与安全文本渲染，不持有页面状态或会话记录。 */

function clientError(message, code, status) {
  const error = new Error(message);
  error.code = code;
  if (status !== undefined) error.status = status;
  return error;
}

function abortError() {
  return new DOMException('已停止生成。', 'AbortError');
}

function serverMessage(value, fallback) {
  let detail = typeof value?.error === 'string' ? value.error
    : value?.error?.message || value?.detail || value?.message;
  if (Array.isArray(detail)) detail = detail.map((item) => item?.msg).filter(Boolean).join('；');
  return typeof detail === 'string' && detail.trim() ? detail.trim().slice(0, 500) : fallback;
}

async function responseError(response, fallback) {
  let message = fallback;
  try {
    const text = await response.text();
    try { message = serverMessage(JSON.parse(text), fallback); }
    catch {
      if (text.trim() && !text.trim().startsWith('<')) message = text.trim().slice(0, 500);
    }
  } catch { /* 代理返回空响应时，保留明确的默认提示。 */ }
  return clientError(message, 'HTTP_ERROR', response.status);
}

async function fetchJSON(path, timeout = 7000) {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => { timedOut = true; controller.abort(); }, timeout);
  try {
    const response = await fetch(path, { signal: controller.signal, cache: 'no-store', credentials: 'same-origin' });
    if (!response.ok) throw await responseError(response, '服务暂时没有响应，请稍后重试。');
    try { return await response.json(); }
    catch (error) {
      if (timedOut) throw error;
      throw clientError('服务返回的数据格式不正确，请稍后重试。', 'INVALID_RESPONSE');
    }
  } catch (error) {
    if (timedOut) throw clientError('连接服务超时，请检查网络后重试。', 'TIMEOUT');
    if (error.code) throw error;
    throw clientError('无法连接服务，请检查网络后重试。', 'NETWORK_ERROR');
  } finally { clearTimeout(timer); }
}

export async function loadConfig() {
  const value = await fetchJSON('/api/config');
  if (!value || typeof value !== 'object' || Array.isArray(value)) {
    throw clientError('服务配置格式不正确。', 'INVALID_RESPONSE');
  }
  return {
    ...value,
    model: typeof value.model === 'string' && value.model.trim() ? value.model : 'mingmind-local:latest',
    max_tokens: Number.isInteger(value.max_tokens) && value.max_tokens > 0 ? value.max_tokens : 2048,
  };
}

export async function checkHealth() {
  try {
    const value = await fetchJSON('/api/health');
    return value?.status === 'ready';
  } catch { return false; }
}

// SSE 按行解析；CR、LF、CRLF、中文字符和事件都允许跨网络分块。
export async function streamReply(body, { signal, onDelta } = {}) {
  if (signal?.aborted) throw abortError();
  const payload = JSON.stringify({ ...body, stream: true });
  let response;
  try {
    response = await fetch('/api/chat', {
      method: 'POST', signal, credentials: 'same-origin',
      headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' }, body: payload,
    });
  } catch (error) {
    if (signal?.aborted || error.name === 'AbortError') throw abortError();
    throw clientError('无法连接模型服务，请检查网络后重试。', 'NETWORK_ERROR');
  }
  if (signal?.aborted) throw abortError();
  if (!response.ok) throw await responseError(response, '模型暂时无法完成请求，请稍后重试。');
  if (!response.body?.getReader) throw clientError('浏览器暂不支持流式回答，请更新浏览器后重试。', 'UNSUPPORTED_STREAM');

  const reply = { content: '', reasoning: '' };
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let dataLines = [];
  let eventType = '';
  let completed = false;

  function dispatch() {
    const data = dataLines.join('\n');
    const type = eventType;
    dataLines = [];
    eventType = '';
    if (!data.trim() && type !== 'error') return;
    if (data.trim() === '[DONE]') { completed = true; return; }
    let value;
    try { value = JSON.parse(data); }
    catch {
      if (type === 'error') throw clientError(data.trim().slice(0, 500) || '本次回答未能完成。', 'SERVER_STREAM_ERROR');
      throw clientError('回答传输格式不完整，请重试。', 'INVALID_STREAM');
    }
    if (type === 'error' || value?.error) {
      throw clientError(serverMessage(value, '本次回答未能完成，请重试。'), 'SERVER_STREAM_ERROR');
    }
    if (!value || typeof value !== 'object' || Array.isArray(value)) {
      throw clientError('回答传输格式不正确，请重试。', 'INVALID_STREAM');
    }
    const choice = value.choices?.[0];
    const delta = choice?.delta;
    if (delta && typeof delta === 'object') {
      if (typeof delta.content === 'string') reply.content += delta.content;
      const reasoning = delta.reasoning_content ?? delta.reasoning;
      if (typeof reasoning === 'string') reply.reasoning += reasoning;
      if (typeof onDelta === 'function') onDelta({ ...reply });
    }
    if (typeof choice?.finish_reason === 'string' && choice.finish_reason) completed = true;
  }

  function consumeLine(line) {
    if (!line) { dispatch(); return; }
    if (line.startsWith(':')) return;
    const colon = line.indexOf(':');
    const field = colon < 0 ? line : line.slice(0, colon);
    let value = colon < 0 ? '' : line.slice(colon + 1);
    if (value.startsWith(' ')) value = value.slice(1);
    if (field === 'data') dataLines.push(value);
    else if (field === 'event') eventType = value;
  }

  function consumeBuffer(final = false) {
    let start = 0;
    let cursor = 0;
    while (cursor < buffer.length && !completed) {
      const character = buffer[cursor];
      if (character !== '\n' && character !== '\r') { cursor += 1; continue; }
      if (character === '\r' && cursor + 1 === buffer.length && !final) break;
      const length = character === '\r' && buffer[cursor + 1] === '\n' ? 2 : 1;
      consumeLine(buffer.slice(start, cursor));
      cursor += length;
      start = cursor;
    }
    buffer = buffer.slice(start);
    if (final && !completed) {
      if (buffer) consumeLine(buffer);
      buffer = '';
      dispatch();
    }
    if (buffer.length > 1024 * 1024) throw clientError('回答事件过长，请重试。', 'INVALID_STREAM');
  }

  const cancel = () => { reader.cancel().catch(() => {}); };
  signal?.addEventListener('abort', cancel, { once: true });
  try {
    while (!completed) {
      if (signal?.aborted) throw abortError();
      const chunk = await reader.read();
      if (signal?.aborted) throw abortError();
      buffer += decoder.decode(chunk.value, { stream: !chunk.done });
      consumeBuffer(chunk.done);
      if (chunk.done) break;
    }
    if (signal?.aborted) throw abortError();
    if (!completed) throw clientError('连接提前结束，回答未完成，请重试。', 'STREAM_INCOMPLETE');
    return reply;
  } catch (error) {
    if (signal?.aborted || error.name === 'AbortError') throw abortError();
    if (error.code) throw error;
    if (error instanceof TypeError) throw clientError('网络连接中断，请检查网络后重试。', 'NETWORK_ERROR');
    throw error;
  } finally {
    signal?.removeEventListener('abort', cancel);
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function splitThinking(content, reasoning = '', streaming = false) {
  let text = typeof content === 'string' ? content : '';
  let partial = '';
  if (streaming) {
    for (let length = 7; length > 0 && !partial; length -= 1) {
      for (const tag of ['<think>', '</think>']) {
        if (length < tag.length && text.endsWith(tag.slice(0, length))) {
          partial = tag;
          text = text.slice(0, -length);
          break;
        }
      }
    }
  }
  const opening = text.indexOf('<think>');
  const closing = text.indexOf('</think>');
  let inside = closing >= 0 && (opening < 0 || closing < opening);
  if (partial === '</think>' && opening < 0 && closing < 0) inside = true;
  const thoughts = [];
  const answers = [];
  let cursor = 0;
  for (const match of text.matchAll(/<think>|<\/think>/g)) {
    (inside ? thoughts : answers).push(text.slice(cursor, match.index));
    inside = match[0] === '<think>';
    cursor = match.index + match[0].length;
  }
  (inside ? thoughts : answers).push(text.slice(cursor));
  const inline = thoughts.map((part) => part.trim()).filter(Boolean).join('\n\n');
  const separate = typeof reasoning === 'string' ? reasoning.trim() : '';
  const thinking = separate && separate !== inline ? [separate, inline].filter(Boolean).join('\n\n') : inline;
  const answer = answers.join('').trim();
  return { answer, thinking, unfinished: Boolean(streaming && (inside || partial || (separate && !answer))) };
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function safeLink(href) {
  try {
    const url = new URL(href, globalThis.location?.href || 'https://mingmind.invalid/');
    return ['https:', 'http:', 'mailto:'].includes(url.protocol) ? url : null;
  } catch { return null; }
}

function appendInline(parent, text, depth = 0) {
  if (depth > 5) { parent.append(document.createTextNode(text)); return; }
  const pattern = /`([^`\n]+)`|\*\*([^*\n]+)\*\*|__([^_\n]+)__|\[([^\]\n]+)\]\(([^\s)]+)\)|\*([^*\n]+)\*/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    parent.append(document.createTextNode(text.slice(cursor, match.index)));
    if (match[1] !== undefined) parent.append(element('code', '', match[1]));
    else if (match[2] !== undefined || match[3] !== undefined) {
      const strong = element('strong');
      appendInline(strong, match[2] ?? match[3], depth + 1);
      parent.append(strong);
    } else if (match[4] !== undefined) {
      const target = safeLink(match[5]);
      if (target) {
        const link = element('a');
        link.href = target.href;
        if (target.protocol !== 'mailto:') { link.target = '_blank'; link.rel = 'noopener noreferrer'; }
        appendInline(link, match[4], depth + 1);
        parent.append(link);
      } else parent.append(document.createTextNode(match[4]));
    } else {
      const emphasis = element('em');
      appendInline(emphasis, match[6], depth + 1);
      parent.append(emphasis);
    }
    cursor = match.index + match[0].length;
  }
  parent.append(document.createTextNode(text.slice(cursor)));
}

async function copyText(text) {
  if (globalThis.isSecureContext && globalThis.navigator?.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return true;
  }
  // 校园网 HTTP 页面使用选区复制，失败时由按钮提供明确反馈。
  const active = document.activeElement;
  const field = element('textarea');
  field.value = text;
  field.setAttribute('aria-hidden', 'true');
  field.tabIndex = -1;
  field.style.cssText = 'position:fixed;left:-10000px;top:0';
  document.body.append(field);
  let copied = false;
  try {
    field.select();
    copied = document.execCommand('copy');
  } finally {
    field.remove();
    active?.focus?.({ preventScroll: true });
  }
  return copied;
}

function codeBlock(code, language, { copyLabel, copiedLabel, copyErrorLabel, onCopy }) {
  const block = element('div', 'code-block');
  const header = element('div', 'code-heading');
  header.append(element('span', '', language.trim().slice(0, 30) || '代码'));
  const label = (value) => String(typeof value === 'function' ? value() : value);
  const copy = element('button', 'copy-code');
  const caption = element('span', '', label(copyLabel));
  copy.append(caption);
  copy.type = 'button';
  copy.setAttribute('aria-label', label(copyLabel));
  let reset;
  copy.addEventListener('click', async () => {
    if (copy.disabled) return;
    clearTimeout(reset);
    copy.disabled = true;
    try {
      const copied = await (typeof onCopy === 'function' ? onCopy(code, copy) : copyText(code));
      if (copied === false) throw new Error('Copy unavailable');
      caption.textContent = label(copiedLabel);
    } catch { caption.textContent = label(copyErrorLabel); }
    finally {
      copy.disabled = false;
      reset = setTimeout(() => {
        if (copy.isConnected) {
          caption.textContent = label(copyLabel);
          copy.setAttribute('aria-label', label(copyLabel));
        }
      }, 1600);
    }
  });
  header.append(copy);
  const pre = element('pre');
  pre.append(element('code', '', code));
  block.append(header, pre);
  return block;
}

export function renderMarkdown(text, {
  copyLabel = '复制代码', copiedLabel = '已复制', copyErrorLabel = '复制失败', onCopy,
} = {}) {
  const fragment = document.createDocumentFragment();
  const lines = String(text ?? '').replace(/\r\n?/g, '\n').split('\n');
  let index = 0;
  const blockStart = /^\s*(?:#{1,6}\s|`{3,}|~{3,}|>|[-+*]\s|\d+[.)]\s|---+\s*$|\*\*\*+\s*$|___+\s*$)/;
  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) { index += 1; continue; }
    const fence = line.match(/^\s*(`{3,}|~{3,})(.*)$/);
    if (fence) {
      const content = [];
      const ending = new RegExp(`^\\s*${fence[1][0]}{${fence[1].length},}\\s*$`);
      index += 1;
      while (index < lines.length && !ending.test(lines[index])) content.push(lines[index++]);
      if (index < lines.length) index += 1;
      fragment.append(codeBlock(content.join('\n'), fence[2], { copyLabel, copiedLabel, copyErrorLabel, onCopy }));
      continue;
    }
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const item = element(`h${Math.min(heading[1].length + 1, 6)}`);
      appendInline(item, heading[2]);
      fragment.append(item);
      index += 1;
      continue;
    }
    if (/^\s*(?:---+|\*\*\*+|___+)\s*$/.test(line)) { fragment.append(element('hr')); index += 1; continue; }
    if (/^\s*>/.test(line)) {
      const quote = [];
      while (index < lines.length && /^\s*>/.test(lines[index])) quote.push(lines[index++].replace(/^\s*>\s?/, ''));
      const item = element('blockquote');
      appendInline(item, quote.join('\n'));
      fragment.append(item);
      continue;
    }
    const list = line.match(/^\s*(?:([-+*])|(\d+)[.)])\s+(.+)$/);
    if (list) {
      const ordered = list[2] !== undefined;
      const block = element(ordered ? 'ol' : 'ul');
      if (ordered) block.start = Number(list[2]);
      while (index < lines.length) {
        const match = lines[index].match(/^\s*(?:([-+*])|(\d+)[.)])\s+(.+)$/);
        if (!match || (match[2] !== undefined) !== ordered) break;
        const item = element('li');
        appendInline(item, match[3]);
        block.append(item);
        index += 1;
      }
      fragment.append(block);
      continue;
    }
    const paragraph = [];
    while (index < lines.length && lines[index].trim()) {
      if (paragraph.length && blockStart.test(lines[index])) break;
      paragraph.push(lines[index++]);
    }
    const item = element('p');
    appendInline(item, paragraph.join('\n'));
    fragment.append(item);
  }
  return fragment;
}
