import { useEffect, useRef, useState } from 'react';
import { PORTAL_ID, askScout, loadSession, newSessionId } from '../../services/scoutApi';
import ChatHeader from './ChatHeader';
import ChatInput from './ChatInput';
import ChatLauncher from './ChatLauncher';
import ChatMessages from './ChatMessages';
import './ScoutWidget.css';

const SESSION_STORE = `scout_session_${PORTAL_ID}`;

export default function ScoutWidget() {
  const [isOpen, setIsOpen] = useState(false);
  const [isExpanded, setIsExpanded] = useState(false);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [status, setStatus] = useState('');
  const [feedback, setFeedback] = useState({});
  const [sessionId, setSessionId] = useState(
    () => localStorage.getItem(SESSION_STORE) || newSessionId(),
  );

  const scrollRef = useRef(null);
  const inputRef = useRef(null);
  const abortRef = useRef(null);
  const restoredRef = useRef(false);

  useEffect(() => {
    localStorage.setItem(SESSION_STORE, sessionId);
  }, [sessionId]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, isLoading, status]);

  useEffect(() => {
    if (isOpen) {
      inputRef.current?.focus();
    }
  }, [isOpen]);

  // First time the panel opens, bring back the saved conversation for this browser
  useEffect(() => {
    if (!isOpen || restoredRef.current) return undefined;
    restoredRef.current = true;
    const controller = new AbortController();
    loadSession(sessionId, controller.signal)
      .then((restored) => {
        if (restored && restored.length) {
          setMessages((current) => (current.length ? current : restored));
        }
      })
      .catch(() => {
        /* a missing or unreachable history just means we start fresh */
      });
    return () => controller.abort();
  }, [isOpen, sessionId]);

  useEffect(() => () => abortRef.current?.abort(), []);

  const handleSendMessage = async (rawText) => {
    const question = rawText.trim();

    if (!question || isLoading) return;

    setMessages((current) => [
      ...current,
      { id: Date.now(), role: 'user', content: question },
    ]);
    setInput('');
    setIsLoading(true);
    setStatus('Searching documentation…');

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const result = await askScout({
        message: question,
        sessionId,
        signal: controller.signal,
        onStatus: setStatus,
      });

      setMessages((current) => {
        const next = [...current];
        if (result.piiRedacted.length > 0) {
          // Show what was actually searched and stored: sensitive values replaced by placeholders
          for (let i = next.length - 1; i >= 0; i -= 1) {
            if (next[i].role === 'user') {
              next[i] = { ...next[i], content: result.question };
              break;
            }
          }
        }
        next.push({ id: Date.now() + 1, role: 'assistant', ...result });
        return next;
      });
    } catch (error) {
      if (error.name === 'AbortError') return;
      setMessages((current) => [
        ...current,
        {
          id: Date.now() + 1,
          role: 'assistant',
          content:
            error instanceof TypeError
              ? "Can't reach the documentation server. Check that the backend is running."
              : error.message || 'Sorry, I could not get an answer. Please try again.',
          isError: true,
        },
      ]);
    } finally {
      setIsLoading(false);
      setStatus('');
    }
  };

  const resetChat = () => {
    abortRef.current?.abort();
    setIsLoading(false);
    setStatus('');
    setMessages([]);
    setFeedback({});
    setInput('');
    setSessionId(newSessionId());
  };

  const openChat = () => {
    setIsOpen(true);
  };

  const copyText = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch (error) {
      console.error('Clipboard error:', error);
    }
  };

  return (
    <>
      {!isOpen && (
        <ChatLauncher onOpen={openChat} />
      )}

      {isOpen && (
        <section
          className={`scout-panel ${
            isExpanded ? 'scout-panel-expanded' : ''
          }`}
          aria-label="Scout docs assistant"
        >
          <ChatHeader
            isExpanded={isExpanded}
            onReset={resetChat}
            onToggleExpand={() => setIsExpanded((expanded) => !expanded)}
            onClose={() => setIsOpen(false)}
          />

          <main className="scout-conversation" ref={scrollRef}>
            <ChatMessages
              messages={messages}
              isLoading={isLoading}
              status={status}
              feedback={feedback}
              onFeedback={(messageId, value) =>
                setFeedback((current) => ({
                  ...current,
                  [messageId]: value,
                }))
              }
              onCopy={copyText}
              onSendMessage={handleSendMessage}
            />
          </main>

          <ChatInput
            inputRef={inputRef}
            value={input}
            isLoading={isLoading}
            onChange={setInput}
            onSendMessage={handleSendMessage}
          />
        </section>
      )}
    </>
  );
}
