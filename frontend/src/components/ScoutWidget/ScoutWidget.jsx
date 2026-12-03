import { useEffect, useRef, useState } from 'react';
import { PORTAL, askScout, loadSuggestions } from '../../services/scoutApi';
import ChatHeader from './ChatHeader';
import ChatHistory from './ChatHistory';
import ChatInput from './ChatInput';
import ChatLauncher from './ChatLauncher';
import ChatMessages from './ChatMessages';
import Icon from './Icon';
import ScoutAvatar from './ScoutAvatar';

const HISTORY_STORAGE_KEY = 'scout-chat-history';

function readChatHistory() {
  try {
    const savedHistory = localStorage.getItem(HISTORY_STORAGE_KEY);
    if (!savedHistory) return [];

    const parsedHistory = JSON.parse(savedHistory);
    return Array.isArray(parsedHistory)
      ? parsedHistory.filter(
          (conversation) =>
            conversation &&
            typeof conversation.id === 'string' &&
            typeof conversation.title === 'string' &&
            Array.isArray(conversation.messages) &&
            typeof conversation.createdAt === 'string' &&
            typeof conversation.updatedAt === 'string' &&
            !Number.isNaN(Date.parse(conversation.updatedAt)),
        )
      : [];
  } catch (error) {
    console.error('Failed to load chat history:', error);
    return [];
  }
}

export default function ScoutWidget() {
  const [isOpen, setIsOpen] = useState(false);
  const [isExpanded, setIsExpanded] = useState(false);
  const [isMobileSidebarOpen, setIsMobileSidebarOpen] = useState(false);
  const [isSidebarSearchOpen, setIsSidebarSearchOpen] = useState(false);
  const [sidebarSearch, setSidebarSearch] = useState('');
  const [messages, setMessages] = useState([]);
  const [conversations, setConversations] = useState(readChatHistory);
  const [activeConversationId, setActiveConversationId] = useState(null);
  const [isHistoryOpen, setIsHistoryOpen] = useState(false);
  const [isViewingHistoryConversation, setIsViewingHistoryConversation] =
    useState(false);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [feedback, setFeedback] = useState({});
  const [showSuggestions, setShowSuggestions] = useState(true);
  const [deleteTarget, setDeleteTarget] = useState(null);

  const [status, setStatus] = useState('');
  const [notice, setNotice] = useState('');
  const [portalInfo, setPortalInfo] = useState(PORTAL);

  const scrollRef = useRef(null);
  const inputRef = useRef(null);
  const abortRef = useRef(null);
  const suggestionsLoadedRef = useRef(false);
  const activeConversationTitle =
    conversations.find(
      (conversation) => conversation.id === activeConversationId,
    )?.title || 'New chat';

  useEffect(() => {
    try {
      localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(conversations));
    } catch (error) {
      console.error('Failed to save chat history:', error);
    }
  }, [conversations]);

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

  useEffect(() => () => abortRef.current?.abort(), []);

  // First time the panel opens, replace the built-in starter questions with the ones the
  // backend generated from the current docs (silently keeps the fallback if unavailable)
  useEffect(() => {
    if (!isOpen || suggestionsLoadedRef.current) return;
    suggestionsLoadedRef.current = true;
    loadSuggestions().then((generated) => {
      if (!generated) return;
      const shuffled = [...generated.questions].sort(() => Math.random() - 0.5);
      setPortalInfo((current) => ({
        ...current,
        blurb: generated.description || current.blurb,
        examples: shuffled.slice(0, 3),
      }));
    });
  }, [isOpen]);

  // Sends a question. With replaceLast, the newest question and its answer are swapped for this one (edit).
  const submitQuestion = async (rawText, replaceLast = false) => {
    const question = rawText.trim();

    if (
      !question ||
      isLoading ||
      isHistoryOpen ||
      isViewingHistoryConversation
    ) {
      return;
    }

    // Edit mode only ever applies to the newest question/answer pair
    let baseMessages = messages;
    let previousMessages = null;
    let replaceTurnId;
    if (replaceLast) {
      const [lastUser, lastAnswer] = messages.slice(-2);
      if (lastUser?.role !== 'user' || lastAnswer?.role !== 'assistant') return;
      if (!lastAnswer.turnId && !lastAnswer.isError) return;
      replaceTurnId = lastAnswer.turnId || undefined; // a failed answer was never saved, so nothing to replace
      previousMessages = messages;
      baseMessages = messages.slice(0, -2);
    }

    const conversationId =
      activeConversationId ||
      `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    const previousConversation = conversations.find(
      (conversation) => conversation.id === conversationId,
    );
    const timestamp = new Date().toISOString();
    setShowSuggestions(false);
    setNotice('');

    const userMessage = {
      id: Date.now(),
      role: 'user',
      content: question,
      createdAt: timestamp,
    };
    const nextMessages = [...baseMessages, userMessage];

    setActiveConversationId(conversationId);
    setMessages(nextMessages);
    if (!replaceLast) setInput(''); // an edit must not wipe what is being typed in the main box
    setIsLoading(true);
    setStatus('Searching documentation…');
    setConversations((current) => {
      const existing = current.find(
        (conversation) => conversation.id === conversationId,
      );

      if (existing) {
        return current.map((conversation) =>
          conversation.id === conversationId
            ? {
                ...conversation,
                // editing the very first question: the title follows it (unless it was renamed)
                title:
                  replaceLast &&
                  baseMessages.length === 0 &&
                  conversation.title === previousMessages[0]?.content
                    ? question
                    : conversation.title,
                messages: replaceLast
                  ? nextMessages
                  : [...conversation.messages, userMessage],
                updatedAt: timestamp,
              }
            : conversation,
        );
      }

      return [
        {
          id: conversationId,
          title: question,
          messages: nextMessages,
          createdAt: timestamp,
          updatedAt: timestamp,
        },
        ...current,
      ];
    });

    // Stop (or a failed edit) must leave the chat exactly as the server has it.
    // Edit: put the original question and answer back. New question: drop it from the history and
    // give its text back to the input box so nothing the user typed is lost.
    const restorePrevious = () => {
      setMessages(previousMessages);
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === conversationId
            ? {
                ...conversation,
                title: previousConversation?.title ?? conversation.title,
                messages: previousMessages,
                updatedAt: previousConversation?.updatedAt ?? conversation.updatedAt,
              }
            : conversation,
        ),
      );
    };
    const dropUnansweredQuestion = () => {
      setMessages((current) =>
        current.filter((message) => message.id !== userMessage.id),
      );
      setConversations((current) =>
        current.flatMap((conversation) => {
          if (conversation.id !== conversationId) return [conversation];
          const remaining = conversation.messages.filter(
            (message) => message.id !== userMessage.id,
          );
          if (remaining.length === 0) return [];
          return [
            {
              ...conversation,
              messages: remaining,
              updatedAt: previousConversation?.updatedAt ?? conversation.updatedAt,
            },
          ];
        }),
      );
      if (baseMessages.length === 0) {
        setActiveConversationId((current) =>
          current === conversationId ? null : current,
        );
        setShowSuggestions(true);
      }
      setInput((current) => current || question);
    };

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const result = await askScout({
        message: question,
        sessionId: conversationId, // the backend keeps the conversation context under this id
        replaceTurnId,
        signal: controller.signal,
        onStatus: setStatus,
      });

      const assistantMessage = {
        id: Date.now() + 1,
        role: 'assistant',
        content: result.content,
        mode: result.mode,
        sources: result.sources || [],
        relatedQuestions: result.relatedQuestions || [],
        usage: result.usage,
        model: result.model,
        attemptsUsed: result.attemptsUsed,
        turnId: result.turnId, // lets the user edit the question that led to this answer
        createdAt: new Date().toISOString(),
      };

      // If sensitive values were masked, keep only the masked wording (screen and saved history)
      const maskedQuestion = result.piiRedacted.length > 0 ? result.question : null;
      const applyMask = (list) =>
        maskedQuestion
          ? list.map((m) => (m.id === userMessage.id ? { ...m, content: maskedQuestion } : m))
          : list;

      setMessages((current) => [...applyMask(current), assistantMessage]);
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === conversationId
            ? {
                ...conversation,
                title:
                  maskedQuestion && conversation.title === question
                    ? maskedQuestion
                    : conversation.title,
                messages: [...applyMask(conversation.messages), assistantMessage],
                updatedAt: assistantMessage.createdAt,
              }
            : conversation,
        ),
      );
    } catch (error) {
      if (error.name === 'AbortError') {
        // Stopped by the user: the server cancelled the request and saved nothing
        if (replaceLast) restorePrevious();
        else dropUnansweredQuestion();
        return;
      }
      if (replaceLast) {
        // The old turn is still the saved one on the server, so show it again and explain what went wrong
        restorePrevious();
        setNotice(
          error instanceof TypeError
            ? "Can't reach the documentation server. Your question was not changed."
            : error.message ||
                'Sorry, your question could not be updated. Please try again.',
        );
        return;
      }
      const errorMessage = {
        id: Date.now() + 1,
        role: 'assistant',
        content:
          error instanceof TypeError
            ? "Can't reach the documentation server. Check that the backend is running."
            : error.message ||
              'Sorry, I could not get an answer. Please try again.',
        isError: true,
        createdAt: new Date().toISOString(),
      };
      setMessages((current) => [...current, errorMessage]);
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === conversationId
            ? {
                ...conversation,
                messages: [...conversation.messages, errorMessage],
                updatedAt: errorMessage.createdAt,
              }
            : conversation,
        ),
      );
    } finally {
      setIsLoading(false);
      setStatus('');
    }
  };

  const handleSendMessage = (text) => submitQuestion(text, false);
  const handleEditLastMessage = (text) => submitQuestion(text, true);
  const handleStop = () => abortRef.current?.abort();

  const resetChat = () => {
    setNotice('');
    setMessages([]);
    setActiveConversationId(null);
    setIsHistoryOpen(false);
    setIsViewingHistoryConversation(false);
    setIsMobileSidebarOpen(false);
    setFeedback({});
    setInput('');
    setShowSuggestions(true);
  };

  const clearHistory = () => {
    if (
      !window.confirm(
        'Clear all saved conversations? This cannot be undone.',
      )
    ) {
      return;
    }

    setConversations([]);
    setMessages([]);
    setActiveConversationId(null);
    setIsViewingHistoryConversation(false);
    setFeedback({});
    setInput('');
    setShowSuggestions(true);
  };

  const deleteActiveConversation = () => {
    if (!activeConversationId) return;
    if (!window.confirm('Delete this conversation? This cannot be undone.')) {
      return;
    }

    setConversations((current) =>
      current.filter(
        (conversation) => conversation.id !== activeConversationId,
      ),
    );
    setMessages([]);
    setActiveConversationId(null);
    setIsViewingHistoryConversation(false);
    setIsHistoryOpen(true);
    setFeedback({});
    setInput('');
    setShowSuggestions(true);
  };

  const openConversation = (conversation) => {
    setNotice('');
    setMessages(conversation.messages);
    setActiveConversationId(conversation.id);
    setIsHistoryOpen(false);
    setIsViewingHistoryConversation(false);
    setIsMobileSidebarOpen(false);
    setFeedback({});
    setShowSuggestions(false);
  };

  const deleteConversation = (conversation) => {
    setDeleteTarget(conversation);
  };

  const confirmDeleteConversation = () => {
    if (!deleteTarget) return;
    setConversations((current) =>
      current.filter((item) => item.id !== deleteTarget.id),
    );
    setDeleteTarget(null);
  };

  const renameConversation = (conversation, nextTitle) => {
    if (!nextTitle || nextTitle === conversation.title) return;

    setConversations((current) =>
      current.map((item) =>
        item.id === conversation.id
          ? { ...item, title: nextTitle, updatedAt: new Date().toISOString() }
          : item,
      ),
    );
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
          {deleteTarget && (
            <div
              className="scout-delete-overlay"
              role="presentation"
              onMouseDown={(event) => {
                if (event.target === event.currentTarget) {
                  setDeleteTarget(null);
                }
              }}
            >
              <div
                className="scout-delete-dialog"
                role="dialog"
                aria-modal="true"
                aria-labelledby="scout-delete-title"
              >
                <h2 id="scout-delete-title">Delete conversation?</h2>
                <p>This action cannot be undone.</p>
                <div className="scout-delete-actions">
                  <button
                    type="button"
                    className="scout-delete-cancel"
                    onClick={() => setDeleteTarget(null)}
                  >
                    Cancel
                  </button>
                  <button
                    type="button"
                    className="scout-delete-confirm"
                    onClick={confirmDeleteConversation}
                  >
                    Delete
                  </button>
                </div>
              </div>
            </div>
          )}
          <ChatHeader
            isExpanded={isExpanded}
            isSidebarOpen={isMobileSidebarOpen}
            onNewChat={resetChat}
            onToggleSidebar={() =>
              setIsMobileSidebarOpen((open) => !open)
            }
            onToggleExpand={() => {
              setIsExpanded((expanded) => !expanded);
              setIsMobileSidebarOpen(false);
            }}
            onClose={() => setIsOpen(false)}
          />

          {isExpanded && (
            <>
              {isMobileSidebarOpen && (
                <button
                  type="button"
                  className="scout-mobile-sidebar-backdrop"
                  aria-label="Close chat history"
                  onClick={() => setIsMobileSidebarOpen(false)}
                />
              )}
              <aside
                className={`scout-expanded-sidebar ${
                  isMobileSidebarOpen ? 'scout-expanded-sidebar-open' : ''
                }`}
                aria-label="Chat history"
              >
              <div className="scout-expanded-sidebar-brand">
                <div className="scout-expanded-sidebar-identity">
                  <ScoutAvatar />
                  <span>
                    <strong>Scout</strong>
                    <small>Docs Assistant</small>
                  </span>
                </div>
                <button
                  type="button"
                  className="scout-expanded-sidebar-search"
                  data-tooltip={
                    isSidebarSearchOpen
                      ? 'Close conversation search'
                      : 'Search conversations'
                  }
                  aria-label={
                    isSidebarSearchOpen
                      ? 'Close conversation search'
                      : 'Search conversations'
                  }
                  aria-expanded={isSidebarSearchOpen}
                  onClick={() => {
                    if (isSidebarSearchOpen) setSidebarSearch('');
                    setIsSidebarSearchOpen(!isSidebarSearchOpen);
                  }}
                >
                  <Icon name="search" size={18} />
                </button>
              </div>
              <button
                type="button"
                className="scout-expanded-new-chat"
                onClick={resetChat}
              >
                <Icon name="edit" size={16} />
                <span>New chat</span>
              </button>
              <ChatHistory
                conversations={conversations}
                onSelectConversation={openConversation}
                onClearHistory={clearHistory}
                onDeleteConversation={deleteConversation}
                onRenameConversation={renameConversation}
                showSidebarSearch
                isSidebarSearchOpen={isSidebarSearchOpen}
                sidebarSearch={sidebarSearch}
                onSidebarSearchChange={setSidebarSearch}
              />
              </aside>
            </>
          )}

          <main className="scout-conversation" ref={scrollRef}>
            {isExpanded && (
              <div className="scout-expanded-conversation-header">
                <h1>{activeConversationTitle}</h1>
                <div className="scout-expanded-conversation-actions">
                  <button
                    type="button"
                    data-tooltip="Restore"
                    aria-label="Restore chat"
                    onClick={() => setIsExpanded(false)}
                  >
                    <Icon name="restore" />
                  </button>
                  <button
                    type="button"
                    data-tooltip="Close"
                    aria-label="Close chat"
                    onClick={() => setIsOpen(false)}
                  >
                    <Icon name="close" />
                  </button>
                </div>
              </div>
            )}
            {isHistoryOpen && !isExpanded ? (
              <ChatHistory
                conversations={conversations}
                onSelectConversation={openConversation}
                onClearHistory={clearHistory}
                onDeleteConversation={deleteConversation}
                onRenameConversation={renameConversation}
              />
            ) : (
              <ChatMessages
                messages={messages}
                isLoading={isLoading}
                isReadOnly={isViewingHistoryConversation}
                feedback={feedback}
                onFeedback={(messageId, value) =>
                  setFeedback((current) => ({
                    ...current,
                    [messageId]: value,
                  }))
                }
                onCopy={copyText}
                onSendMessage={handleSendMessage}
                onEditLastMessage={handleEditLastMessage}
                notice={notice}
                showSuggestions={showSuggestions}
                portalInfo={portalInfo}
                status={status}
              />
            )}
          </main>

          {isHistoryOpen && !isExpanded ? (
            <footer className="scout-history-footer">
              <button type="button" onClick={resetChat}>
                <Icon name="edit" size={16} />
                New conversation
              </button>
            </footer>
          ) : isViewingHistoryConversation ? (
            <footer className="scout-readonly-footer">
              <span>Previous conversation (read-only)</span>
              <button
                type="button"
                onClick={deleteActiveConversation}
                className="scout-readonly-icon-button scout-readonly-delete"
                title="Delete conversation"
                aria-label="Delete this conversation"
              >
                <Icon name="trash" size={14} />
              </button>
            </footer>
          ) : (
            <ChatInput
              inputRef={inputRef}
              value={input}
              isLoading={isLoading}
              onChange={setInput}
              onSendMessage={handleSendMessage}
              onStop={handleStop}
            />
          )}
        </section>
      )}
    </>
  );
}