import { useEffect, useRef, useState } from "react";
import { getSessionTokens } from "../api.js";

const fmt = (n) => (n || 0).toLocaleString();

export default function TokenUsageModal({ portal, apiKey, sessionId, onClose }) {
  const [data, setData] = useState(null);
  const [error, setError] = useState("");
  const dialogRef = useRef(null);
  const closeRef = useRef(null);

  useEffect(() => {
    let cancelled = false;
    getSessionTokens(portal, apiKey, sessionId)
      .then((d) => !cancelled && setData(d))
      .catch((e) => !cancelled && setError(e.message || "Could not load token usage."));
    return () => {
      cancelled = true;
    };
  }, [portal, apiKey, sessionId]);

  // Focus handling: move focus in, trap Tab, close on Escape, restore focus on close
  useEffect(() => {
    const previous = document.activeElement;
    closeRef.current?.focus();
    const onKey = (e) => {
      if (e.key === "Escape") onClose();
      if (e.key !== "Tab") return;
      const focusable = dialogRef.current?.querySelectorAll("button, [href], input, [tabindex]:not([tabindex='-1'])");
      if (!focusable || focusable.length === 0) return;
      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      if (e.shiftKey && document.activeElement === first) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && document.activeElement === last) {
        e.preventDefault();
        first.focus();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("keydown", onKey);
      previous?.focus?.();
    };
  }, [onClose]);

  return (
    <div className="modal-scrim" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div className="modal" role="dialog" aria-modal="true" aria-labelledby="usage-title" ref={dialogRef}>
        <div className="modal-head">
          <h2 id="usage-title">Token usage for this chat</h2>
          <button type="button" className="icon-btn" onClick={onClose} ref={closeRef} aria-label="Close">
            <svg width="16" height="16" viewBox="0 0 14 14" aria-hidden="true">
              <path d="M3 3l8 8M11 3l-8 8" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
            </svg>
          </button>
        </div>

        {error && <p className="field-error">{error}</p>}
        {!data && !error && <p className="muted">Loading...</p>}

        {data && (
          <>
            <dl className="totals">
              <div>
                <dt>Total</dt>
                <dd>{fmt(data.totals.total_tokens)}</dd>
              </div>
              <div>
                <dt>Sent to model</dt>
                <dd>{fmt(data.totals.prompt_tokens)}</dd>
              </div>
              <div>
                <dt>Written by model</dt>
                <dd>{fmt(data.totals.completion_tokens)}</dd>
              </div>
            </dl>

            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Question</th>
                    <th scope="col">Answered by</th>
                    <th scope="col" className="num">Sent</th>
                    <th scope="col" className="num">Written</th>
                    <th scope="col" className="num">Total</th>
                  </tr>
                </thead>
                <tbody>
                  {data.turns.map((t) => (
                    <tr key={t.turn_id}>
                      <td className="q">{t.question}</td>
                      <td>{t.model || "Instant reply"}</td>
                      <td className="num">{fmt(t.usage?.prompt_tokens)}</td>
                      <td className="num">{fmt(t.usage?.completion_tokens)}</td>
                      <td className="num">{fmt(t.usage?.total_tokens)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
