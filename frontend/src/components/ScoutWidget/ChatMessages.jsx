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
          isReadOnly={isReadOnly}
          showSuggestions={showSuggestions}
        />
      ))}
      {isLoading && <LoadingIndicator status={status} />}
    </div>
  );
}
