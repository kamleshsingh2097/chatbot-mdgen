import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';

const PII_MARK = '@@pii:';
const PII_RE = /\[REDACTED_([A-Z_]+)\]/g;

function PiiBadge({ kind }) {
  return (
    <span
      className="scout-pii"
      title="Sensitive value masked before it was searched or stored"
    >
      {kind.toLowerCase().replace(/_/g, ' ')} hidden
    </span>
  );
}

/** Plain text (e.g. the user's own message) with [REDACTED_*] placeholders shown as badges. */
export function PiiText({ text }) {
  const parts = [];
  let last = 0;
  for (const match of String(text || '').matchAll(PII_RE)) {
    if (match.index > last) parts.push(text.slice(last, match.index));
    parts.push(<PiiBadge key={match.index} kind={match[1]} />);
    last = match.index + match[0].length;
  }
  if (last < String(text || '').length) parts.push(text.slice(last));
  return <>{parts}</>;
}

const components = {
  a: ({ href, children }) => (
    <a href={href} target="_blank" rel="noopener noreferrer">
      {children}
    </a>
  ),
  code({ className, children, ...props }) {
    const text = String(children);
    if (text.startsWith(PII_MARK)) return <PiiBadge kind={text.slice(PII_MARK.length)} />;
    return (
      <code className={className} {...props}>
        {children}
      </code>
    );
  },
  table: ({ children }) => (
    <div className="scout-table-scroll">
      <table>{children}</table>
    </div>
  ),
  img: () => null, // answers are text only
};

export default function AnswerText({ text }) {
  const prepared = String(text || '').replace(PII_RE, (_, kind) => `\`${PII_MARK}${kind}\``);

  return (
    <div className="scout-answer-text">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>
        {prepared}
      </ReactMarkdown>
    </div>
  );
}
