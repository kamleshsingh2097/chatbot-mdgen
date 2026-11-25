function formatWhen(iso) {
  if (!iso) return "";
  const then = new Date(iso);
  const minutes = Math.round((Date.now() - then.getTime()) / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes} min ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours} h ago`;
  return then.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export default function Sidebar({ open, onClose, connected, sessions, activeId, busy, onNew, onSelect, onDelete }) {
  return (
    <>
      <div className={`scrim ${open ? "show" : ""}`} onClick={onClose} aria-hidden="true" />
      <aside className={`sidebar ${open ? "open" : ""}`} aria-label="Saved chats">
        <div className="sidebar-head">
          <h1>Docs assistant</h1>
          <button type="button" className="primary-btn" onClick={onNew} disabled={!connected || busy}>
            New chat
          </button>
        </div>

        {!connected && <p className="sidebar-empty">Connect to a portal to see its saved chats.</p>}
        {connected && sessions.length === 0 && (
          <p className="sidebar-empty">Your chats for this portal will be saved here.</p>
        )}

        <ul className="session-list">
          {sessions.map((s) => (
            <li key={s.session_id} className={s.session_id === activeId ? "active" : ""}>
              <button
                type="button"
                className="session-open"
                onClick={() => onSelect(s.session_id)}
                disabled={busy}
                aria-current={s.session_id === activeId ? "true" : undefined}
                title={s.chat_summary || s.title}
              >
                <span className="session-title">{s.title}</span>
                <span className="session-meta">
                  {s.turn_count} {s.turn_count === 1 ? "message" : "messages"}, {formatWhen(s.updated_at)}
                </span>
              </button>
              <button
                type="button"
                className="session-delete"
                onClick={() => onDelete(s.session_id)}
                disabled={busy}
                aria-label={`Delete chat: ${s.title}`}
              >
                <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
                  <path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
                </svg>
              </button>
            </li>
          ))}
        </ul>
      </aside>
    </>
  );
}
