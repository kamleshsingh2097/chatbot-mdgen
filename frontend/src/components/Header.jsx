import { PORTALS } from "../portals.js";

export default function Header({ portal, onPortalChange, busy, canShowTokens, onOpenTokens, onOpenMenu }) {
  return (
    <header className="topbar">
      <button type="button" className="icon-btn menu-btn" onClick={onOpenMenu} aria-label="Open saved chats">
        <svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true">
          <path d="M3 5.5h14M3 10h14M3 14.5h14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
        </svg>
      </button>

      <div className="portal-switch" role="group" aria-label="Documentation portal">
        {PORTALS.map((p) => (
          <button
            key={p.id}
            type="button"
            className={p.id === portal ? "active" : ""}
            aria-pressed={p.id === portal}
            disabled={busy && p.id !== portal}
            onClick={() => onPortalChange(p.id)}
          >
            {p.label}
          </button>
        ))}
      </div>

      <button type="button" className="text-btn" onClick={onOpenTokens} disabled={!canShowTokens}>
        Token usage
      </button>
    </header>
  );
}
