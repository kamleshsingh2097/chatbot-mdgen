const API_BASE = (import.meta.env.VITE_API_BASE || "").replace(/\/+$/, "");
export const DOCS_BASE = (import.meta.env.VITE_DOCS_BASE_URL || "").replace(/\/+$/, "");

export const assetUrl = (path) => (/^https?:\/\//.test(path) ? path : `${API_BASE}${path}`);

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

async function toApiError(res) {
  let detail = "";
  try {
    const body = await res.json();
    detail = body.detail;
  } catch {
    /* body was not JSON */
  }
  if (Array.isArray(detail)) detail = detail.map((d) => d.msg).join("; ");
  return new ApiError(res.status, detail ? String(detail) : `Request failed (${res.status})`);
}

const authHeaders = (key) => ({ "Content-Type": "application/json", "X-Portal-Key": key });

async function request(path, { portal, key, method = "GET" }) {
  const res = await fetch(`${API_BASE}/api/v1${path}?portal_id=${encodeURIComponent(portal)}`, {
    method,
    headers: authHeaders(key),
  });
  if (!res.ok) throw await toApiError(res);
  return res.json();
}

export const listSessions = (portal, key) => request("/sessions", { portal, key });
export const getSession = (portal, key, id) => request(`/sessions/${id}`, { portal, key });
export const getSessionTokens = (portal, key, id) => request(`/sessions/${id}/tokens`, { portal, key });
export const deleteSession = (portal, key, id) => request(`/sessions/${id}`, { portal, key, method: "DELETE" });

/**
 * POST a question and read the server-sent events:
 *   {type:"status", message}  ...  {type:"answer", ...ChatResponse}  {type:"done"}
 * EventSource cannot POST or send headers, so the stream is parsed by hand.
 */
export async function streamChat({ portal, key, sessionId, question, signal, onStatus, onAnswer }) {
  const res = await fetch(`${API_BASE}/api/v1/chat/stream`, {
    method: "POST",
    headers: authHeaders(key),
    body: JSON.stringify({ question, portal_id: portal, session_id: sessionId }),
    signal,
  });
  if (!res.ok) throw await toApiError(res);

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let gotAnswer = false;

  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    let end;
    while ((end = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const line = block.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      const event = JSON.parse(line.slice(5).trim());
      if (event.type === "status") onStatus(event.message);
      else if (event.type === "answer") {
        gotAnswer = true;
        onAnswer(event);
      } else if (event.type === "error") throw new ApiError(502, event.message);
    }
  }
  if (!gotAnswer) throw new ApiError(502, "The connection closed before an answer arrived.");
}
