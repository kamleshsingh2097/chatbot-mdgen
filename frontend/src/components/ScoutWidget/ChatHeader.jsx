import Icon from './Icon';
import ScoutAvatar from './ScoutAvatar';

export default function ChatHeader({
  isExpanded,
  isHistoryOpen,
  isLoading,
  onBack,
  onBackToLatest,
  onToggleHistory,
  onToggleExpand,
  onClose,
}) {
  return (
    <header className="scout-header">
      <div className="scout-brand">
        <ScoutAvatar />
        <span>
          <strong>Scout</strong>
          <small>Docs Assistant</small>
        </span>
      </div>

      <div className="scout-header-actions">
        {onBackToLatest ? (
          <button
            type="button"
            title="Back to latest conversation"
            aria-label="Back to latest conversation"
            onClick={onBackToLatest}
          >
            <Icon name="back" size={16} />
          </button>
        ) : onBack ? (
          <button
            type="button"
            title={isHistoryOpen ? 'Back to latest conversation' : 'Back to history'}
            aria-label={isHistoryOpen ? 'Back to latest conversation' : 'Back to history'}
            onClick={onBack}
          >
            <Icon name="back" size={16} />
          </button>
        ) : (
          <button
            title="Chat history"
            aria-label="Chat history"
            onClick={onToggleHistory}
          >
            <Icon name="history" />
          </button>
        )}
        <button
          title={isExpanded ? 'Restore' : 'Expand'}
          aria-label="Expand or restore chat"
          onClick={onToggleExpand}
        >
          <Icon name="expand" />
        </button>
        <button title="Close" aria-label="Close chat" onClick={onClose}>
          <Icon name="close" />
        </button>
      </div>
    </header>
  );
}
