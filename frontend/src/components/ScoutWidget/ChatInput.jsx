import Icon from './Icon';

export default function ChatInput({
  inputRef,
  value,
  isLoading,
  onChange,
  onSendMessage,
  onStop,
}) {
  const handleSubmit = (event) => {
    event.preventDefault();
    onSendMessage(value);
  };

  const handleKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey) {
      event.preventDefault();
      onSendMessage(value);
    }
  };

  return (
    <footer className="scout-footer">
      <form className="scout-input-wrap" onSubmit={handleSubmit}>
        <textarea
          ref={inputRef}
          rows="1"
          value={value}
          onChange={(event) => onChange(event.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask about the docs..."
          aria-label="Ask Scout about the docs"
        />
        {isLoading ? (
          <button
            type="button"
            className="scout-stop-button"
            onClick={onStop}
            aria-label="Stop generating"
            title="Stop"
          >
            <Icon name="stop" size={14} />
          </button>
        ) : (
          <button
            type="submit"
            disabled={!value.trim()}
            aria-label="Send message"
          >
            <Icon name="send" size={18} />
          </button>
        )}
      </form>

      <p>Scout can make mistakes. Verify answers in the linked pages.</p>
    </footer>
  );
}