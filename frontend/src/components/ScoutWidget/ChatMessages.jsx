import Icon from './Icon';
import LoadingIndicator from './LoadingIndicator';
import { PiiText } from './AnswerText';
import Chatbot from '../Response/chatbot';
import { PORTAL } from '../../services/scoutApi';

const SUGGESTIONS = PORTAL.examples;

function WelcomeMessage({ onSendMessage }) {
  return (
    <div className="scout-empty-state">
      <div className="scout-intro">
        Hi! I’m Scout. Ask me anything about the {PORTAL.label} portal docs —{' '}
        {PORTAL.blurb}.
      </div>
      <div className="scout-eyebrow">TRY ASKING</div>
      <div className="scout-suggestions">
        {SUGGESTIONS.map((question) => (
          <button key={question} onClick={() => onSendMessage(question)}>
            {question}
            <Icon name="arrow" size={16} />
          </button>
        ))}
      </div>
    </div>
  );
}

function ChatMessage({ message, ...props }) {
  if (message.role === 'user') {
    return (
      <div className="scout-user-row">
        <div className="scout-user-bubble">
          <PiiText text={message.content} />
        </div>
      </div>
    );
  }

  return <Chatbot message={message} {...props} />;
}

export default function ChatMessages({
  messages,
  isLoading,
  status,
  feedback,
  onFeedback,
  onCopy,
  onSendMessage,
}) {
  if (messages.length === 0) {
    return <WelcomeMessage onSendMessage={onSendMessage} />;
  }

  return (
    <div className="scout-message-list">
      {messages.map((message) => (
        <ChatMessage
          key={message.id}
          message={message}
          feedback={feedback}
          onFeedback={onFeedback}
          onCopy={onCopy}
          onSendMessage={onSendMessage}
        />
      ))}
      {isLoading && <LoadingIndicator status={status} />}
    </div>
  );
}
