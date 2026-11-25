import { useEffect, useRef, useState } from "react";
import { portalById } from "../portals.js";

const MAX_WORDS = 300; // matches the backend limit

export default function ChatInput({ onSend, disabled, portal }) {
  const [text, setText] = useState("");
  const ref = useRef(null);
  const words = text.trim() ? text.trim().split(/\s+/).length : 0;
  const tooLong = words > MAX_WORDS;

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 180)}px`;
  }, [text]);

  useEffect(() => {
    if (!disabled) ref.current?.focus();
  }, [disabled]);

  const submit = () => {
    const question = text.trim();
    if (!question || disabled || tooLong) return;
    onSend(question);
    setText("");
  };

  return (
    <div className="input-row">
      <label htmlFor="question" className="sr-only">
        Ask a question about the {portalById(portal).label} portal
      </label>
      <textarea
        id="question"
        ref={ref}
        rows={1}
        value={text}
        placeholder={`Ask about the ${portalById(portal).label} portal`}
        onChange={(e) => setText(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          }
        }}
      />
      <button type="button" className="primary-btn" onClick={submit} disabled={disabled || !text.trim() || tooLong}>
        Send
      </button>
      {words > 250 && (
        <p className={`word-count ${tooLong ? "over" : ""}`}>
          {words} of {MAX_WORDS} words{tooLong ? ". Shorten your question to send it." : ""}
        </p>
      )}
    </div>
  );
}
