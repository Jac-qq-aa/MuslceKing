import React, { Component, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import {
  Activity,
  Bot,
  CheckCircle2,
  Dumbbell,
  Loader2,
  MessageSquarePlus,
  RefreshCcw,
  Send,
  Settings,
  User,
  Wifi,
  WifiOff,
} from 'lucide-react';
import './styles.css';

const defaultApiBase =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api/v1';

const suggestions = [
  '如何练深蹲',
  '用哑铃练胸有哪些动作',
  '深蹲主要练哪些肌肉',
  '不用器械怎么练核心',
];

function createUserId() {
  const key = 'muscleking_user_id';
  try {
    const existing = window.localStorage.getItem(key);
    if (existing) return existing;
    const next = makeId();
    window.localStorage.setItem(key, next);
    return next;
  } catch {
    return makeId();
  }
}

function makeId() {
  if (globalThis.crypto?.randomUUID) {
    return globalThis.crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

function formatTime(date) {
  return new Intl.DateTimeFormat('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
  }).format(date);
}

async function sendChat({ apiBase, message, sessionId, userId }) {
  const response = await fetch(`${apiBase.replace(/\/$/, '')}/chat/`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      message,
      session_id: sessionId,
      user_id: userId,
    }),
  });

  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail || response.statusText || '请求失败';
    throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
  }
  return payload;
}

function App() {
  const [apiBase, setApiBase] = useState(defaultApiBase);
  const [sessionId, setSessionId] = useState('');
  const [messages, setMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      text: '你好，我是 MuscleKing。可以问我动作步骤、目标肌群、器械选择和训练知识。',
      route: 'ready',
      time: new Date(),
    },
  ]);
  const [input, setInput] = useState('如何练深蹲');
  const [isSending, setIsSending] = useState(false);
  const [lastError, setLastError] = useState('');
  const [lastRoute, setLastRoute] = useState('');
  const userId = useMemo(createUserId, []);
  const inputRef = useRef(null);

  const canSend = input.trim().length > 0 && !isSending;

  async function submit(nextText = input) {
    const text = nextText.trim();
    if (!text || isSending) return;

    setLastError('');
    setIsSending(true);
    setInput('');

    const userMessage = {
      id: makeId(),
      role: 'user',
      text,
      time: new Date(),
    };
    setMessages((current) => [...current, userMessage]);

    try {
      const result = await sendChat({
        apiBase,
        message: text,
        sessionId: sessionId || null,
        userId,
      });

      setSessionId(result.session_id || sessionId);
      setLastRoute(result.route || '');

      setMessages((current) => [
        ...current,
        {
          id: result.message_id || makeId(),
          role: 'assistant',
          text: result.message || '没有返回内容。',
          route: result.route,
          routeLogic: result.route_logic,
          sources: result.sources || [],
          time: new Date(),
        },
      ]);
    } catch (error) {
      setLastError(error.message);
      setMessages((current) => [
        ...current,
        {
          id: makeId(),
          role: 'assistant',
          text: `请求失败：${error.message}`,
          route: 'error',
          time: new Date(),
        },
      ]);
    } finally {
      setIsSending(false);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  }

  function resetSession() {
    setSessionId('');
    setLastRoute('');
    setLastError('');
    setMessages([
      {
        id: makeId(),
        role: 'assistant',
        text: '已开启新会话。',
        route: 'ready',
        time: new Date(),
      },
    ]);
    inputRef.current?.focus();
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <Dumbbell size={24} />
          </div>
          <div>
            <h1>MuscleKing</h1>
            <p>健身知识图谱助手</p>
          </div>
        </div>

        <section className="panel">
          <div className="panel-title">
            <Settings size={16} />
            <span>连接</span>
          </div>
          <label className="field">
            <span>API Base</span>
            <input
              value={apiBase}
              onChange={(event) => setApiBase(event.target.value)}
              spellCheck="false"
            />
          </label>
          <div className="status-list">
            <StatusRow
              icon={lastError ? WifiOff : Wifi}
              label="后端状态"
              value={lastError ? '异常' : '待请求'}
              tone={lastError ? 'bad' : 'neutral'}
            />
            <StatusRow
              icon={Activity}
              label="最近路由"
              value={lastRoute || '-'}
              tone="neutral"
            />
            <StatusRow
              icon={CheckCircle2}
              label="Session"
              value={sessionId ? '已建立' : '新会话'}
              tone={sessionId ? 'good' : 'neutral'}
            />
          </div>
        </section>

        <section className="panel">
          <div className="panel-title">
            <MessageSquarePlus size={16} />
            <span>示例</span>
          </div>
          <div className="suggestion-list">
            {suggestions.map((item) => (
              <button
                key={item}
                type="button"
                onClick={() => submit(item)}
                disabled={isSending}
              >
                {item}
              </button>
            ))}
          </div>
        </section>

        <button className="reset-button" type="button" onClick={resetSession}>
          <RefreshCcw size={16} />
          新会话
        </button>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <h2>训练问答</h2>
            <p>使用 Neo4j 图谱与 Milvus 向量知识库回答健身问题</p>
          </div>
          <div className="runtime-pill">
            {isSending ? <Loader2 className="spin" size={16} /> : <CheckCircle2 size={16} />}
            <span>{isSending ? '处理中' : '就绪'}</span>
          </div>
        </header>

        <div className="message-feed">
          {messages.map((message) => (
            <MessageBubble key={message.id} message={message} />
          ))}
          {isSending && (
            <div className="typing-row">
              <Loader2 className="spin" size={18} />
              <span>正在查询图谱和知识库</span>
            </div>
          )}
        </div>

        <form
          className="composer"
          onSubmit={(event) => {
            event.preventDefault();
            submit();
          }}
        >
          <textarea
            ref={inputRef}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            placeholder="输入健身问题，例如：如何练深蹲"
            rows={3}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                submit();
              }
            }}
          />
          <button type="submit" disabled={!canSend} aria-label="发送">
            {isSending ? <Loader2 className="spin" size={20} /> : <Send size={20} />}
          </button>
        </form>
      </section>
    </main>
  );
}

class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { error: null };
  }

  static getDerivedStateFromError(error) {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <main className="error-screen">
          <div>
            <h1>页面加载失败</h1>
            <p>{this.state.error.message || String(this.state.error)}</p>
            <button type="button" onClick={() => window.location.reload()}>
              刷新页面
            </button>
          </div>
        </main>
      );
    }
    return this.props.children;
  }
}

function StatusRow({ icon: Icon, label, value, tone }) {
  return (
    <div className="status-row">
      <Icon className={`status-icon ${tone}`} size={16} />
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function MessageBubble({ message }) {
  const isUser = message.role === 'user';
  const Icon = isUser ? User : Bot;
  const mediaSources = (message.sources || []).filter((source) => source.url);

  return (
    <article className={`message ${isUser ? 'user' : 'assistant'}`}>
      <div className="avatar">
        <Icon size={18} />
      </div>
      <div className="message-body">
        <div className="message-meta">
          <span>{isUser ? '你' : 'MuscleKing'}</span>
          <time>{formatTime(message.time)}</time>
          {message.route && <code>{message.route}</code>}
        </div>
        <div className="message-text">{message.text}</div>
        {message.routeLogic && <p className="route-logic">{message.routeLogic}</p>}
        {mediaSources.length > 0 && (
          <div className="media-grid">
            {mediaSources.slice(0, 2).map((source) => (
              <figure key={source.url} className="exercise-media">
                <img src={source.url} alt={source.source || 'exercise media'} loading="lazy" />
                <figcaption>{source.source || '动作演示'}</figcaption>
              </figure>
            ))}
          </div>
        )}
        {message.sources?.length > 0 && (
          <div className="sources">
            {message.sources.slice(0, 4).map((source, index) => (
              <span key={`${source.source || source.document_id || index}`}>
                {source.source || source.document_id || `source-${index + 1}`}
              </span>
            ))}
          </div>
        )}
      </div>
    </article>
  );
}

createRoot(document.getElementById('root')).render(
  <ErrorBoundary>
    <App />
  </ErrorBoundary>,
);
