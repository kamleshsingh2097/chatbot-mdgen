import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { DOCS_BASE } from "../api.js";

const PII_MARK = "@@pii:";
const PII_RE = /\[REDACTED_([A-Z_]+)\]/g;

function LockIcon() {
  return (
    <svg width="11" height="11" viewBox="0 0 12 12" aria-hidden="true">
      <rect x="2" y="5.5" width="8" height="5.5" rx="1" fill="currentColor" />
      <path d="M4 5.5V4a2 2 0 014 0v1.5" fill="none" stroke="currentColor" strokeWidth="1.3" />
    </svg>
  );
}

function PiiBadge({ kind }) {
  return (
    <span className="pii-badge" title="Sensitive value masked before it was searched or stored">
      <LockIcon />
      {kind.toLowerCase().replace(/_/g, " ")} hidden
    </span>
  );
}

/** Plain text (e.g. the user's own message) with [REDACTED_*] placeholders shown as lock badges. */
export function PiiText({ text }) {
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(PII_RE)) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    parts.push(<PiiBadge key={match.index} kind={match[1]} />);
    last = match.index + match[0].length;
  }
  if (last < text.length) parts.push(text.slice(last));
  return <>{parts}</>;
}

const components = {
  a({ href = "", children }) {
    // Docs links like /client/getting-started/dashboard point at the Docusaurus site
    const target = href.startsWith("/") && DOCS_BASE ? `${DOCS_BASE}${href}` : href;
    return (
      <a href={target} target="_blank" rel="noopener noreferrer">
        {children}
      </a>
    );
  },
  code({ className, children, ...props }) {
    const text = String(children);
    if (text.startsWith(PII_MARK)) return <PiiBadge kind={text.slice(PII_MARK.length)} />;
    return (
      <code className={className} {...props}>
        {children}
      </code>
    );
  },
  table({ children }) {
    return (
      <div className="table-scroll">
        <table>{children}</table>
      </div>
    );
  },
  img({ src, alt }) {
    return <img src={src} alt={alt || ""} loading="lazy" />;
  },
};

export default function MarkdownRenderer({ text }) {
  // Turn [REDACTED_EMAIL] into a marker that the `code` renderer displays as a badge
  const prepared = (text || "").replace(PII_RE, (_, kind) => `\`${PII_MARK}${kind}\``);
  return (
    <div className="markdown">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
