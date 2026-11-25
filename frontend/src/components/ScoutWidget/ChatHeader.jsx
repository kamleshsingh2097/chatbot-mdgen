import Icon from './Icon';
import ScoutAvatar from './ScoutAvatar';

export default function ChatHeader({
  isExpanded,
  onReset,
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
        <button
          title="New conversation"
          aria-label="New conversation"
          onClick={onReset}
        >
          <Icon name="history" />
        </button>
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
