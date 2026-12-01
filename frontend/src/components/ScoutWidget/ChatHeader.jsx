import Icon from './Icon';
import ScoutAvatar from './ScoutAvatar';

export default function ChatHeader({
  isExpanded,
  isSidebarOpen,
  onToggleSidebar,
  onNewChat,
  onToggleExpand,
  onClose,
}) {
  return (
    <header className="scout-header">
      {isExpanded && (
        <button
          type="button"
          className="scout-mobile-sidebar-toggle"
          data-tooltip={isSidebarOpen ? 'Close history' : 'Open history'}
          aria-label={isSidebarOpen ? 'Close chat history' : 'Open chat history'}
          aria-expanded={isSidebarOpen}
          onClick={onToggleSidebar}
        >
          <Icon name="sidebar" />
        </button>
      )}
      <div className="scout-brand">
        <ScoutAvatar />
        <span>
          <strong>Scout</strong>
          <small>Docs Assistant</small>
        </span>
      </div>

      <div className="scout-header-actions">
        <button
          type="button"
          data-tooltip="New chat"
          aria-label="Start a new chat"
          onClick={onNewChat}
        >
          <Icon name="edit" size={16} />
        </button>
        <button
          type="button"
          data-tooltip={isExpanded ? 'Restore' : 'Expand'}
          aria-label="Expand or restore chat"
          onClick={onToggleExpand}
        >
          <Icon name={isExpanded ? 'restore' : 'expand'} />
        </button>
        <button
          type="button"
          data-tooltip="Close"
          aria-label="Close chat"
          onClick={onClose}
        >
          <Icon name="close" />
        </button>
      </div>
    </header>
  );
}
