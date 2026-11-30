import AnswerText from '../ScoutWidget/AnswerText';
import Icon from '../ScoutWidget/Icon';
import ScoutAvatar from '../ScoutWidget/ScoutAvatar';

export default function Chatbot({
  message,
  feedback,
  onFeedback,
  onCopy,
  onSendMessage,
  isReadOnly,
  showRelatedQuestions = false,
}) {
  return (
    <article className="scout-assistant-message">
      <div className="scout-assistant-label">
        <ScoutAvatar className="scout-avatar-tiny" />
        <strong>Scout</strong>
      </div>

      <AnswerText text={message.content} />

      {message.code && (
        <div className="scout-code-block">
          <div className="scout-code-top">
            <span>{message.code.language || 'code'}</span>
            <button onClick={() => onCopy(message.code.content)}>
              <Icon name="copy" size={14} />
              Copy
            </button>
          </div>
          <pre>
            <code>{message.code.content}</code>
          </pre>
        </div>
      )}

      {message.sources?.length > 0 && (
        <div className="scout-sources">
          <div className="scout-eyebrow">
            SOURCES · {message.sources.length}
          </div>
          <div className="scout-source-list">
            {message.sources.map((source, index) => (
              <a
                key={`${source.title}-${index}`}
                href={source.url || '#'}
                target={source.url ? '_blank' : undefined}
                rel="noreferrer"
              >
                <span>{index + 1}</span>
                {source.title}
              </a>
            ))}
          </div>
        </div>
      )}

      {(message.attemptsUsed === 0 || message.usage?.total_tokens > 0) && (
        <p className="scout-meta">
          {message.attemptsUsed === 0
            ? 'Instant reply. No tokens used.'
            : `${message.usage.total_tokens.toLocaleString()} tokens${
                message.model ? `, answered by ${message.model}` : ''
              }${
                message.attemptsUsed > 1
                  ? `, found on search attempt ${message.attemptsUsed}`
                  : ''
              }`}
        </p>
      )}

      <div className="scout-answer-actions">
        <div className="scout-feedback">
          <button
            className={feedback[message.id] === 'up' ? 'selected' : ''}
            aria-label="Helpful"
            onClick={() => onFeedback(message.id, 'up')}
          >
            <Icon name="like" />
          </button>
          <button
            className={feedback[message.id] === 'down' ? 'selected' : ''}
            aria-label="Not helpful"
            onClick={() => onFeedback(message.id, 'down')}
          >
            <Icon name="dislike" />
          </button>
          <button
            aria-label="Copy answer"
            onClick={() => onCopy(message.content)}
          >
            <Icon name="copy" />
          </button>
        </div>

        {message.fullPageUrl && (
          <a
            className="scout-full-page"
            href={message.fullPageUrl}
            target="_blank"
            rel="noreferrer"
          >
            Open full page
            <Icon name="external" size={14} />
          </a>
        )}
      </div>

      {!isReadOnly &&
        showRelatedQuestions &&
        message.relatedQuestions?.length > 0 && (
        <div className="scout-related">
          <div className="scout-eyebrow">RELATED QUESTIONS</div>
          {message.relatedQuestions.map((question, index) => (
            <button
              key={`${question}-${index}`}
              onClick={() => onSendMessage(question)}
            >
              {question}
              <Icon name="arrow" size={15} />
            </button>
          ))}
        </div>
      )}
    </article>
  );
}
