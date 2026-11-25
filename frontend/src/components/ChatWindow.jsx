import { useEffect, useRef } from "react";
import MarkdownRenderer, { PiiText } from "./MarkdownRenderer.jsx";
import { DOCS_BASE, assetUrl } from "../api.js";
import { portalById } from "../portals.js";

function uniqueSources(sources = []) {
  const seen = new Set();
  return sources.filter((s) => {
    const id = s.url || `${s.document}#${s.section}`;
    if (seen.has(id)) return false;
    seen.add(id);
    return true;
  });
}

function uniqueImages(sources = [], limit = 3) {
  const seen = new Set();
  const out = [];
  for (const s of sources) {
    for (const src of s.images || []) {
      if (!seen.has(src) && out.length < limit) {
        seen.add(src);
        out.push({ src, title: s.title || s.document });
      }
    }
  }
  return out;
}

function Sources({ sources }) {
  const items = uniqueSources(sources);
  const images = uniqueImages(sources);
  if (items.length === 0) return null;

  return (
    <section className="sources" aria-label="Sources">
      <h3>Sources</h3>
      <ul>
        {items.map((s) => {
          const label = s.section ? `${s.title || s.document}: ${s.section}` : s.title || s.document;
          const key = s.url || `${s.document}#${s.section}`;
          return (
            <li key={key}>
              {s.url && DOCS_BASE ? (
                <a href={`${DOCS_BASE}${s.url}`} target="_blank" rel="noopener noreferrer">
                  {label}
                </a>
              ) : (
                <span title={s.url || s.document}>{label}</span>
              )}
            </li>
          );
        })}
      </ul>
      {images.length > 0 && (
        <div className="shots">
          {images.map((img) => (
            <a key={img.src} href={assetUrl(img.src)} target="_blank" rel="noopener noreferrer">
              <img src={assetUrl(img.src)} alt={`Screenshot from ${img.title}`} loading="lazy" />
            </a>
          ))}
        </div>
      )}
    </section>
  );
}

function UsageLine({ message }) {
  const total = message.usage?.total_tokens || 0;
  if (message.attemptsUsed === 0) return <p className="meta">Instant reply. No tokens used.</p>;
  if (!total) return null;
  const parts = [`${total.toLocaleString()} tokens`];
  if (message.model) parts.push(`answered by ${message.model}`);
  if (message.attemptsUsed > 1) parts.push(`found on search attempt ${message.attemptsUsed}`);
  return <p className="meta">{parts.join(", ")}</p>;
}

function Message({ message }) {
  if (message.role === "user") {
    return (
      <div className="msg user">
        <p>
          <PiiText text={message.text} />
        </p>
      </div>
    );
  }
  if (message.error) {
    return (
      <div className="msg bot error" role="alert">
        <p>{message.text}</p>
      </div>
    );
  }
  return (
    <article className="msg bot">
      <MarkdownRenderer text={message.text} />
      <Sources sources={message.sources} />
      <UsageLine message={message} />
    </article>
  );
}

export default function ChatWindow({ messages, portal, loading, onSuggest }) {
  const endRef = useRef(null);
  const info = portalById(portal);

  useEffect(() => {
    endRef.current?.scrollIntoView({ block: "end" });
  }, [messages, loading]);

  return (
    <div className="conversation">
      {messages.length === 0 ? (
        <div className="empty">
          <h2>Ask about the {info.label} portal</h2>
          <p>{info.blurb}. Answers come only from this portal&rsquo;s documentation, with links to the pages they use.</p>
          <ul>
            {info.examples.map((q) => (
              <li key={q}>
                <button type="button" onClick={() => onSuggest(q)} disabled={loading}>
                  {q}
                </button>
              </li>
            ))}
          </ul>
        </div>
      ) : (
        <div className="thread" aria-live="polite">
          {messages.map((m, i) => (
            <Message key={i} message={m} />
          ))}
        </div>
      )}
      <div ref={endRef} />
    </div>
  );
}
