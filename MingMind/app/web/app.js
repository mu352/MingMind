import { checkHealth, loadConfig, renderMarkdown, splitThinking, streamReply } from './chat-client.js';
import { translations } from './labels.js';

const byId = (id) => document.getElementById(id);
const home = byId('home-view');
const studio = byId('chat-view');
const homePrompt = byId('home-prompt');
const chatPrompt = byId('chat-prompt');
const sendButton = byId('chat-send');
const thread = byId('thread');
const scroll = byId('studio-scroll');
const settings = byId('settings-dialog');
const storageKey = 'mingmind.conversations.v1';
const settingsKey = 'mingmind.preferences.v1';
const languageKey = 'mingmind-studio-language-v2';
const conversationLimit = 40;
const fields = {
  temperature: 'temperature', 'top-p': 'topP',
  'max-tokens': 'maxTokens', 'history-turns': 'historyTurns',
};

const preferences = restorePreferences();
const { conversations, activeId: restoredId } = restoreConversations();
let lastActiveId = restoredId;
let language = readStorage(languageKey) === 'en' ? 'en' : 'zh';
let active = null;
let request = null;
let configPromise = null;
let modelStatus = 'checking';
let healthRequest = 0;
let draftView = null;
let noticeTimer;

function t(key) {
  return translations[language][key] ?? translations.zh[key] ?? key;
}

function readStorage(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function readJSON(key, fallback) {
  try { return JSON.parse(readStorage(key)) ?? fallback; } catch { return fallback; }
}

function numberIn(value, low, high, fallback) {
  return Number.isFinite(value) ? Math.min(high, Math.max(low, value)) : fallback;
}

function restorePreferences() {
  const saved = readJSON(settingsKey, {});
  return {
    temperature: numberIn(saved.temperature, 0, 1.5, .8),
    topP: numberIn(saved.topP, .05, 1, .8),
    maxTokens: Math.round(numberIn(saved.maxTokens, 128, 2048, 1024)),
    historyTurns: Math.round(numberIn(saved.historyTurns, 0, 8, 3)),
    expandThinking: saved.expandThinking !== false,
  };
}

function completedPairs(messages) {
  const pairs = [];
  for (let index = 0; index + 1 < messages.length; index += 2) {
    const [question, reply] = [messages[index], messages[index + 1]];
    if (question?.role !== 'user' || typeof question.content !== 'string' ||
        reply?.role !== 'assistant' || typeof reply.content !== 'string') break;
    const { answer, thinking } = splitThinking(reply.content, reply.reasoning);
    if (!question.content.trim() || !answer) break;
    pairs.push({ role: 'user', content: question.content },
      { role: 'assistant', content: answer, reasoning: thinking });
  }
  return pairs;
}

function restoreConversations() {
  const saved = readJSON(storageKey, {});
  const items = Array.isArray(saved.conversations) ? saved.conversations : [];
  const restored = items.filter(item => typeof item?.id === 'string' && /^[\w-]+$/.test(item.id)
    && Array.isArray(item.messages)).slice(0, conversationLimit).map(item => ({
    id: item.id,
    title: typeof item.title === 'string' ? item.title.slice(0, 80) : '',
    updatedAt: Number(item.updatedAt) || 0,
    messages: completedPairs(item.messages),
    draft: null,
  }));
  return { conversations: restored, activeId: saved.activeId || '' };
}

function persist() {
  try {
    const saved = conversations.filter(chat => chat.messages.length || chat.id === lastActiveId)
      .slice(0, conversationLimit).map(({ id, title, updatedAt, messages }) => ({ id, title, updatedAt, messages }));
    localStorage.setItem(storageKey, JSON.stringify({ activeId: lastActiveId, conversations: saved }));
    localStorage.setItem(settingsKey, JSON.stringify(preferences));
  } catch { notice('storageError'); }
}

function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function icon(id) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#' + id);
  svg.append(use);
  return svg;
}

function label(tag, key, className = '') {
  const result = node(tag, className, t(key));
  result.dataset.i18n = key;
  return result;
}

function action(key, symbol, run, className = 'turn-action', showLabel = true) {
  const button = node('button', className);
  button.type = 'button';
  button.dataset.i18nAriaLabel = key;
  button.setAttribute('aria-label', t(key));
  if (symbol) button.append(icon(symbol));
  if (showLabel) button.append(label('span', key));
  button.addEventListener('click', run);
  return button;
}

function setLanguage(next) {
  language = next === 'en' ? 'en' : 'zh';
  document.documentElement.lang = language === 'en' ? 'en' : 'zh-CN';
  document.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
  document.querySelectorAll('[data-i18n-placeholder]').forEach(el => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  document.querySelectorAll('[data-i18n-aria-label]').forEach(el => {
    el.setAttribute('aria-label', t(el.dataset.i18nAriaLabel));
  });
  document.querySelectorAll('[data-language]').forEach(button => {
    button.setAttribute('aria-pressed', String(button.dataset.language === language));
  });
  thread.querySelectorAll('.copy-code').forEach(button => {
    button.setAttribute('aria-label', t('copyCode'));
    const text = button.querySelector('span');
    if (text) text.textContent = t('copyCode');
  });
  try { localStorage.setItem(languageKey, language); } catch {}
  updateChrome();
}

function notice(key) {
  let status = byId('app-notice');
  if (!status) {
    status = node('p', 'app-notice');
    status.id = 'app-notice';
    status.setAttribute('role', 'status');
    document.body.append(status);
  }
  status.textContent = t(key);
  status.hidden = false;
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => { status.hidden = true; }, 2500);
}

function updateChrome() {
  const busy = request?.chat === active && Boolean(active);
  const send = t(busy ? 'stopGeneration' : 'sendQuestion');
  sendButton.setAttribute('aria-busy', String(busy));
  sendButton.setAttribute('aria-label', send);
  sendButton.title = send;
  sendButton.formNoValidate = busy;
  sendButton.replaceChildren(icon(busy ? 'stop' : 'arrow-up'));

  const status = byId('model-status');
  status.dataset.state = modelStatus;
  status.textContent = t(modelStatus);
  const heading = active?.title || t('newChat');
  byId('thread-title').textContent = heading;
  document.title = active?.title ? heading + ' · MingMind' : t('pageTitle');
  const menu = byId('menu-toggle');
  menu.setAttribute('aria-label', t(studio.classList.contains('sidebar-open') ? 'closeSidebar' : 'openSidebar'));
  byId('thinking-toggle').setAttribute('aria-pressed', String(preferences.expandThinking));
}

function openSidebar(open) {
  studio.classList.toggle('sidebar-open', open);
  byId('studio-backdrop').hidden = !open;
  byId('menu-toggle').setAttribute('aria-expanded', String(open));
  updateChrome();
}

function createChat() {
  const chat = {
    id: crypto.randomUUID?.() || Date.now().toString(36) + '-' + Math.random().toString(36).slice(2),
    title: '', updatedAt: Date.now(), messages: [], draft: null,
  };
  conversations.unshift(chat);
  return chat;
}

function showChat(chat) {
  if (active !== chat) {
    request?.controller.abort();
    chatPrompt.value = '';
  }
  active = chat;
  lastActiveId = chat.id;
  home.hidden = true;
  studio.hidden = false;
  openSidebar(false);
  renderHistory();
  renderThread(true);
  persist();
}

function goToChat(chat) {
  showChat(chat);
  if (location.hash !== '#chat/' + chat.id) location.hash = 'chat/' + chat.id;
}

function readRoute() {
  const id = location.hash.startsWith('#chat/') ? location.hash.slice(6) : '';
  const selected = id && conversations.find(chat => chat.id === id);
  if (selected) {
    if (active !== selected || studio.hidden) showChat(selected);
    return;
  }
  if (active) request?.controller.abort();
  active = null;
  studio.hidden = true;
  home.hidden = false;
  updateChrome();
}

function deleteChat(chat) {
  if (!window.confirm(t('confirmDelete'))) return;
  if (request?.chat === chat) request.controller.abort();
  conversations.splice(conversations.indexOf(chat), 1);
  if (active === chat) {
    const next = conversations.find(item => item.messages.length || item.draft) || createChat();
    goToChat(next);
  } else renderHistory();
  persist();
}

function renderHistory() {
  const list = byId('history-list');
  list.replaceChildren();
  const recent = conversations.filter(chat => chat.messages.length || chat.draft)
    .sort((a, b) => b.updatedAt - a.updatedAt).slice(0, conversationLimit);
  if (!recent.length) list.append(label('p', 'emptyHistory', 'history-empty'));
  for (const chat of recent) {
    const row = node('div', 'history-row');
    const item = node('button', 'history-item');
    item.type = 'button';
    if (chat === active) {
      item.classList.add('is-active');
      item.setAttribute('aria-current', 'page');
    }
    item.append(icon('message'), chat.title ? node('span', '', chat.title) : label('span', 'newChat'));
    item.addEventListener('click', () => goToChat(chat));
    row.append(item, action('deleteChat', 'trash', () => deleteChat(chat), 'history-delete', false));
    list.append(row);
  }
}

function brandMark() {
  const image = node('img');
  image.src = '/static/logo.svg';
  image.alt = '';
  return image;
}

function addQuestion(text) {
  const turn = node('section', 'turn turn-user');
  turn.dataset.i18nAriaLabel = 'yourQuestion';
  turn.setAttribute('aria-label', t('yourQuestion'));
  turn.append(node('p', 'user-bubble', text));
  thread.append(turn);
}

function answerShell() {
  const turn = node('article', 'turn turn-answer');
  const meta = node('header', 'answer-meta');
  meta.append(brandMark(), label('strong', 'brandTitle'));
  const details = node('details', 'thinking');
  details.open = preferences.expandThinking;
  const summary = node('summary');
  summary.append(icon('thought'), label('span', 'thinking'), icon('chevron'));
  const thinking = node('div', 'thinking-body');
  details.append(summary, thinking);
  const prose = node('div', 'prose');
  const actions = node('div', 'turn-actions');
  turn.append(meta, details, prose, actions);
  thread.append(turn);
  return { details, thinking, prose, actions };
}

function renderAnswer(view, answer, thinking, streaming = false, unfinished = false) {
  view.details.hidden = !thinking && !unfinished;
  view.thinking.textContent = thinking;
  view.prose.classList.toggle('stream-preview', streaming && Boolean(answer));
  if (answer) {
    const options = {
      copyLabel: () => t('copyCode'), copiedLabel: () => t('copied'), copyErrorLabel: () => t('copyFailed'),
    };
    view.prose.replaceChildren(renderMarkdown(answer, options));
  } else {
    view.prose.replaceChildren();
    if (streaming && !thinking) view.prose.append(label('p', 'preparing', 'reply-pending'));
  }
}

async function copyAnswer(text) {
  try {
    if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(text);
    else {
      const field = node('textarea', 'sr-only');
      field.value = text;
      document.body.append(field);
      try {
        field.select();
        if (!document.execCommand('copy')) throw new Error('clipboard unavailable');
      } finally { field.remove(); }
    }
    notice('copied');
  } catch { notice('copyFailed'); }
}

function showDraftFeedback(container, chat, draft) {
  if (draft.status === 'failed') {
    const error = draft.errorCode ? label('p', draft.errorCode, 'turn-error')
      : node('p', 'turn-error', draft.error || t('failed'));
    error.setAttribute('role', 'alert');
    container.append(error);
  } else if (draft.status === 'stopped') {
    container.append(label('p', 'stopped', 'reply-stopped'));
  }
  container.append(action('retry', 'retry', () => {
    if (active === chat) sendQuestion(draft.query, draft.base);
  }, 'retry-button'));
}

function toBottom() {
  scroll.scrollTo({ top: scroll.scrollHeight, behavior: 'instant' });
}

function renderThread(follow = false) {
  const previousTop = scroll.scrollTop;
  draftView = null;
  thread.replaceChildren();
  if (!active) return;
  const chat = active;
  const draft = chat.draft;
  const replacing = draft && draft.base.length < chat.messages.length;
  const visible = replacing && draft.status === 'streaming' ? draft.base : chat.messages;
  if (!visible.length && !draft) {
    const empty = node('div', 'thread-empty');
    empty.append(brandMark(), label('h2', 'emptyThread'));
    thread.append(empty);
  }
  for (let index = 0; index + 1 < visible.length; index += 2) {
    const [question, reply] = [visible[index], visible[index + 1]];
    addQuestion(question.content);
    const view = answerShell();
    renderAnswer(view, reply.content, reply.reasoning);
    view.actions.append(action('copy', 'copy', () => copyAnswer(reply.content)));
    if (!draft && index + 2 === visible.length) {
      view.actions.append(action('regenerate', 'retry', () => sendQuestion(question.content, visible.slice(0, -2))));
    }
  }
  if (draft) {
    if (replacing && draft.status !== 'streaming') {
      const feedback = node('div', 'turn');
      showDraftFeedback(feedback, chat, draft);
      thread.append(feedback);
    } else {
      addQuestion(draft.query);
      const view = answerShell();
      const streaming = draft.status === 'streaming';
      const { answer, thinking, unfinished } = splitThinking(draft.content, draft.reasoning, streaming);
      renderAnswer(view, answer, thinking, streaming, unfinished);
      if (streaming) draftView = view;
      else showDraftFeedback(view.prose, chat, draft);
    }
  }
  if (follow) toBottom();
  else scroll.scrollTop = previousTop;
  updateChrome();
}

function getConfig() {
  if (!configPromise) {
    configPromise = loadConfig().catch(error => {
      configPromise = null;
      throw error;
    });
  }
  return configPromise;
}

function markStatus(status) {
  modelStatus = status;
  updateChrome();
}

async function refreshHealth() {
  const check = ++healthRequest;
  markStatus('checking');
  const online = await checkHealth();
  if (check === healthRequest) markStatus(online ? 'ready' : 'offline');
}

function queueDraftRender(current) {
  if (current.frame) return;
  current.frame = requestAnimationFrame(() => {
    current.frame = 0;
    if (request !== current || active !== current.chat || !draftView) return;
    const follow = scroll.scrollHeight - scroll.scrollTop - scroll.clientHeight < 100;
    const draft = current.chat.draft;
    const { answer, thinking, unfinished } = splitThinking(draft.content, draft.reasoning, true);
    renderAnswer(draftView, answer, thinking, true, unfinished);
    if (follow) toBottom();
  });
}

async function sendQuestion(value, base = active?.messages) {
  const query = value.trim();
  if (!active || !query || request) return;
  const chat = active;
  const draft = { query, base, content: '', reasoning: '', status: 'streaming' };
  const current = { chat, controller: new AbortController(), frame: 0 };
  request = current;
  chat.draft = draft;
  if (!chat.messages.length) chat.title = query.replace(/\s+/g, ' ').slice(0, 38);
  chat.updatedAt = Date.now();
  chatPrompt.value = '';
  renderHistory();
  renderThread(true);

  try {
    const config = await getConfig();
    const context = preferences.historyTurns ? base.slice(-2 * preferences.historyTurns) : [];
    const messages = context.map(({ role, content }) => ({ role, content }));
    messages.push({ role: 'user', content: query });
    const reply = await streamReply({
      model: config.model, messages, temperature: preferences.temperature, top_p: preferences.topP,
      max_tokens: Math.min(preferences.maxTokens, config.max_tokens),
    }, {
      signal: current.controller.signal,
      onDelta: ({ content, reasoning }) => {
        Object.assign(draft, { content, reasoning });
        queueDraftRender(current);
      },
    });
    const { answer, thinking } = splitThinking(reply.content, reply.reasoning);
    if (!answer) {
      draft.errorCode = 'emptyResponse';
      throw new Error(t('emptyResponse'));
    }
    chat.messages = [...base, { role: 'user', content: query },
      { role: 'assistant', content: answer, reasoning: thinking }];
    chat.draft = null;
    markStatus('ready');
    byId('live-status').textContent = t('replyDone');
  } catch (error) {
    const stopped = error?.name === 'AbortError' || current.controller.signal.aborted;
    draft.status = stopped ? 'stopped' : 'failed';
    if (!stopped) {
      draft.error = error?.message;
      if (error?.code === 'NETWORK_ERROR' || error?.status === 503) markStatus('offline');
    }
    byId('live-status').textContent = t(stopped ? 'stopped' : 'failed');
  } finally {
    if (current.frame) cancelAnimationFrame(current.frame);
    if (request === current) request = null;
    persist();
    renderHistory();
    if (active === chat) renderThread(true);
    else updateChrome();
  }
}

function startFromHome(query = '') {
  if (request) return;
  goToChat(createChat());
  if (query) {
    homePrompt.value = '';
    sendQuestion(query);
  } else chatPrompt.focus();
}

byId('home-form').addEventListener('submit', event => {
  event.preventDefault();
  if (homePrompt.value.trim()) startFromHome(homePrompt.value);
});
byId('showcase').addEventListener('click', () => startFromHome());
document.querySelectorAll('.suggestions button').forEach(button => {
  button.addEventListener('click', () => {
    homePrompt.value = language === 'en' ? button.dataset.promptEn : button.dataset.prompt;
    homePrompt.focus();
  });
});
byId('chat-form').addEventListener('submit', event => {
  event.preventDefault();
  if (request?.chat === active) request.controller.abort();
  else sendQuestion(chatPrompt.value);
});
for (const input of [homePrompt, chatPrompt]) {
  input.addEventListener('keydown', event => {
    if (event.key !== 'Enter' || event.shiftKey || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    if (input.value.trim() && !request) input.form.requestSubmit();
  });
}
byId('new-chat').addEventListener('click', () => { goToChat(createChat()); chatPrompt.focus(); });
byId('menu-toggle').addEventListener('click', () => openSidebar(!studio.classList.contains('sidebar-open')));
byId('studio-backdrop').addEventListener('click', () => openSidebar(false));
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && studio.classList.contains('sidebar-open')) {
    openSidebar(false);
    byId('menu-toggle').focus();
  }
});
byId('thinking-toggle').addEventListener('click', () => {
  preferences.expandThinking = !preferences.expandThinking;
  thread.querySelectorAll('.thinking').forEach(item => { item.open = preferences.expandThinking; });
  updateChrome();
  persist();
});

byId('open-settings').addEventListener('click', () => {
  for (const [id, key] of Object.entries(fields)) {
    byId(id).value = preferences[key];
    byId(id + '-value').value = byId(id).value;
  }
  settings.showModal();
});
for (const id of Object.keys(fields)) {
  byId(id).addEventListener('input', () => { byId(id + '-value').value = byId(id).value; });
}
byId('close-settings').addEventListener('click', () => settings.close());
byId('save-settings').addEventListener('click', () => {
  for (const [id, key] of Object.entries(fields)) preferences[key] = Number(byId(id).value);
  persist();
  settings.close();
});

document.querySelectorAll('[data-language]').forEach(button => {
  button.addEventListener('click', () => setLanguage(button.dataset.language));
});
byId('model-status').addEventListener('click', refreshHealth);
window.addEventListener('hashchange', readRoute);
setLanguage(language);
readRoute();
getConfig().catch(() => {});
refreshHealth();
