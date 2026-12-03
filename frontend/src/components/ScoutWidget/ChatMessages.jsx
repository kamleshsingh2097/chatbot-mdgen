import { useState } from 'react';
import Icon from './Icon';
import LoadingIndicator from './LoadingIndicator';
import { PiiText } from './AnswerText';
import Chatbot from '../Response/chatbot';

function WelcomeMessage({ portalInfo, onSendMessage, showSuggestions }) {
  return (
    <div className="scout-empty-state">
      <div className="scout-intro">
        Hi! I’m Scout. Ask me anything about the {portalInfo.label} portal docs —{' '}
        {portalInfo.blurb}.
      </div>
      {showSuggestions && (
        <>
          <div className="scout-eyebrow">TRY ASKING</div>
          <div className="scout-suggestions">
            {portalInfo.examples.map((question) => (
              <button key={question} onClick={() => onSendMessage(question)}>
                {question}
                <Icon name="arrow" size={16} />
              </button>
            ))}
          </div>
        </>
      )}
    </div>
  );
}

function UserMessage({ message, canEdit, onEdit }) {
  const [isEditing, setIsEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const editing = isEditing && canEdit;

  const startEditing = () => {
    setDraft(message.content);
    setIsEditing(true);
  };

  const save = () => {
    const text = draft.trim();
    setIsEditing(false);
    if (text && text !== message.content.trim()) onEdit(text);
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      save();
    } else if (event.key === 'Escape') {
      setIsEditing(false);
    }
  };

  if (editing) {
    return (
      <div className="scout-user-row">
        <div className="scout-edit-box">
          <textarea
            autoFocus
            rows={3}
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            onKeyDown={handleKeyDown}
            onFocus={(event) => {
              const end = event.target.value.length;
              event.target.setSelectionRange(end, end);
            }}
            aria-label="Edit your question"
          />
          <div className="scout-edit-actions">
            <button type="button" onClick={() => setIsEditing(false)}>
              Cancel
            </button>
            <button
              type="button"
              className="scout-edit-save"
              disabled={!draft.trim()}
              onClick={save}
            >
              Send
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="scout-user-row">
      {canEdit && (
        <button
          type="button"
          className="scout-edit-button"
          onClick={startEditing}
          aria-label="Edit question"
          title="Edit question"
        >
          <Icon name="edit" size={13} />
        </button>
      )}
      <div className="scout-user-bubble">
        <PiiText text={message.content} />
      </div>
    </div>
  );
}

function ChatMessage({ message, canEdit, onEdit, ...props }) {
  if (message.role === 'user') {
    return <UserMessage message={message} canEdit={canEdit} onEdit={onEdit} />;
  }

  return (
    <Chatbot
      message={message}
      showRelatedQuestions={props.showSuggestions}
      {...props}
    />
  );
}

export default function ChatMessages({
  messages,
  portalInfo,
  isLoading,
  status,
  feedback,
  onFeedback,
  onCopy,
  onSendMessage,
  onEditLastMessage,
  notice = '',
  isReadOnly = false,
  showSuggestions = true,
}) {
  if (messages.length === 0) {
    return (
      <WelcomeMessage
        portalInfo={portalInfo}
        onSendMessage={onSendMessage}
        showSuggestions={showSuggestions}
      />
    );
  }

  // Only the newest question can be edited, and only while its answer is saved on the server
  // (it carries a turnId) or it failed (nothing was saved). Older chats without a turnId stay read-only.
  const [secondLast, last] = messages.slice(-2);
  const editableId =
    !isLoading &&
    !isReadOnly &&
    onEditLastMessage &&
    secondLast?.role === 'user' &&
    last?.role === 'assistant' &&
    (last.turnId || last.isError)
      ? secondLast.id
      : null;

  return (
    <div className="scout-message-list">
      {messages.map((message) => (
        <ChatMessage
          key={message.id}
          message={message}
          canEdit={message.id === editableId}
          onEdit={onEditLastMessage}
          feedback={feedback}
          onFeedback={onFeedback}
          onCopy={onCopy}
          onSendMessage={onSendMessage}
          isReadOnly={isReadOnly}
          showSuggestions={showSuggestions}
        />
      ))}
      {isLoading && <LoadingIndicator status={status} />}
      {notice && (
        <div className="scout-notice" role="alert">
          {notice}
        </div>
      )}
    </div>
  );
}