import { PORTALS } from '../portals';

const API_BASE = (import.meta.env.VITE_API_BASE || '').replace(/\/+$/, '');
const DOCS_BASE = (import.meta.env.VITE_DOCS_BASE_URL || '').replace(/\/+$/, '');
const PORTAL_KEY = import.meta.env.VITE_PORTAL_KEY || '';

export const PORTAL_ID = PORTALS[import.meta.env.VITE_PORTAL_ID] ? import.meta.env.VITE_PORTAL_ID : 'public';
export const PORTAL = PORTALS[PORTAL_ID];

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function toApiError(res) {
  let detail = '';
  try {
    detail = (await res.json()).detail;
  } catch {
    /* body was not JSON */
  }
  if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join('; ');

  if (res.status === 403) {
    return new ApiError(403, 'The portal key was rejected. Check VITE_PORTAL_KEY in frontend/.env.');
  }
  if (res.status === 429) {
    return new ApiError(429, 'Too many requests. Please wait a moment and try again.');
  }
  return new ApiError(res.status, detail ? String(detail) : `Request failed (${res.status})`);
}

function requireKey() {
  if (!PORTAL_KEY) {
    throw new ApiError(0, 'No portal key set. Add VITE_PORTAL_KEY to frontend/.env and restart the dev server.');
  }
}

const headers = () => ({ 'Content-Type': 'application/json', 'X-Portal-Key': PORTAL_KEY });

// Backend sources -> the chips the widget shows: one per page, with its cited sections as sub-links
function mapSources(sources = []) {
  const link = (url) => (url && DOCS_BASE ? `${DOCS_BASE}${url}` : null);
  const seen = new Set();
  const out = [];
  for (const s of sources) {
    const id = s.url || `${s.document}#${s.section}`;
    if (seen.has(id)) continue;
    seen.add(id);
    out.push({
      // `label` is set by the backend (grouped by page); the fallback keeps older saved chats working
      title: s.label || (s.section ? `${s.title || s.document}: ${s.section}` : s.title || s.document),
      url: link(s.url),
      sections: (s.sections || []).map((sec) => ({ title: sec.title, url: link(sec.url) })),
    });
  }
  return out;
}

function toMessage(a) {
  return {
    content: a.answer,
    mode: a.mode,
    sources: mapSources(a.sources),
    usage: a.usage || {},
    model: a.model,
    attemptsUsed: a.attempts_used,
    turnId: a.turn_id ?? null, // saved turn number on the server; needed to edit this answer's question later
  };
}

/**
 * Ask the docs assistant. Streams progress via onStatus(message), then resolves with the answer.
 * The backend keeps the conversation context for the session id, so only the question is sent.
 * The widget uses each conversation's id as the backend session id.
 * Pass replaceTurnId to edit the last question: the server swaps that turn for this new one.
 */
export async function askScout({ message, sessionId, replaceTurnId, signal, onStatus = () => {} }) {
  requireKey();

  const res = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: 'POST',
    headers: headers(),
    body: JSON.stringify({
      question: message,
      portal_id: PORTAL_ID,
      session_id: sessionId,
      ...(replaceTurnId ? { replace_turn_id: replaceTurnId } : {}),
    }),
    signal,
  });
  if (!res.ok) throw await toApiError(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let result = null;

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let end;
    while ((end = buffer.indexOf('\n\n')) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const line = block.split('\n').find((l) => l.startsWith('data:'));
      if (!line) continue;
      const event = JSON.parse(line.slice(5).trim());

      if (event.type === 'status') onStatus(event.message);
      else if (event.type === 'error') throw new ApiError(502, event.message);
      else if (event.type === 'answer') {
        result = {
          ...toMessage(event),
          relatedQuestions: [], // the backend does not generate follow-up suggestions
          question: event.question, // PII-masked version of what the user typed
          piiRedacted: event.pii_redacted || [],
        };
      }
    }
  }

  if (!result) throw new ApiError(502, 'The connection closed before an answer arrived.');
  return result;
}

/**
 * Description + starter questions the backend generated from this portal's docs.
 * Returns null when none exist yet (or the request fails), so the caller keeps its built-in fallback.
 */
export async function loadSuggestions() {
  if (!PORTAL_KEY) return null;
  try {
    const res = await fetch(
      `${API_BASE}/api/v1/suggestions?portal_id=${encodeURIComponent(PORTAL_ID)}`,
      { headers: headers() },
    );
    if (!res.ok) return null;
    const data = await res.json();
    const questions = Array.isArray(data.questions)
      ? data.questions.filter((q) => typeof q === 'string' && q.trim())
      : [];
    if (questions.length === 0) return null;
    return { description: String(data.description || '').trim(), questions };
  } catch {
    return null;
  }
}