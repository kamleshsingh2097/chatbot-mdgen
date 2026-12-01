import { useState } from 'react';
import Icon from './Icon';

function getHistoryGroup(updatedAt, today, lastWeek) {
  const date = new Date(updatedAt);
  date.setHours(0, 0, 0, 0);

  if (date >= today) return 'Today';
  if (date >= lastWeek) return 'Last 7 days';
  return 'Older';
}

function formatUpdatedAt(value) {
  return new Date(value).toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
  });
}

export default function ChatHistory({
  conversations,
  onSelectConversation,
  onClearHistory,
  onDeleteConversation,
  onRenameConversation,
  showSidebarSearch = false,
  isSidebarSearchOpen = false,
  sidebarSearch = '',
  onSidebarSearchChange,
}) {
  const [localSearch, setLocalSearch] = useState('');
  const [openMenuId, setOpenMenuId] = useState(null);
  const [editingId, setEditingId] = useState(null);
  const [draftTitle, setDraftTitle] = useState('');
  const search = showSidebarSearch ? sidebarSearch : localSearch;
  const setSearch = showSidebarSearch
    ? onSidebarSearchChange
    : setLocalSearch;

  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const lastWeek = new Date(today);
  lastWeek.setDate(lastWeek.getDate() - 7);
  const normalizedSearch = search.trim().toLowerCase();
  const filteredConversations = conversations
    .filter((conversation) => {
      if (!normalizedSearch) return true;
      return (
        conversation.title.toLowerCase().includes(normalizedSearch) ||
        conversation.messages.some(
          (message) =>
            message &&
            typeof message.content === 'string' &&
            message.content.toLowerCase().includes(normalizedSearch),
        )
      );
    })
    .sort(
      (first, second) =>
        new Date(second.updatedAt).getTime() -
        new Date(first.updatedAt).getTime(),
    );
  const groups = ['Today', 'Last 7 days', 'Older'].map((title) => ({
    title,
    conversations: filteredConversations.filter(
      (conversation) =>
        getHistoryGroup(conversation.updatedAt, today, lastWeek) === title,
    ),
  }));
  return (
    <section className="scout-history" aria-label="Chat history">
      {showSidebarSearch && (
        <h2 className="scout-expanded-sidebar-title">Recents</h2>
      )}

      {(!showSidebarSearch || isSidebarSearchOpen) && (
        <label className="scout-history-search">
          <Icon name="search" size={16} />
          <input
            type="search"
            value={search}
            onChange={(event) => setSearch(event.target.value)}
            placeholder="Search conversations"
            aria-label="Search conversations"
            autoFocus={showSidebarSearch && isSidebarSearchOpen}
          />
        </label>
      )}

      {filteredConversations.length === 0 ? (
        <p className="scout-history-empty">
          {conversations.length === 0
            ? 'No previous conversations yet.'
            : 'No conversations match your search.'}
        </p>
      ) : (
        <>
          <div className="scout-history-groups">
            {groups.map(
              (group) =>
                group.conversations.length > 0 && (
                  <section key={group.title} aria-label={group.title}>
                    <h2 className="scout-history-group-title">{group.title}</h2>
                    <ul className="scout-history-list">
                      {group.conversations.map((conversation) => (
                        <li key={conversation.id}>
                          <div
                            className="scout-history-item-wrap"
                            onMouseLeave={() => setOpenMenuId(null)}
                          >
                            <button
                              type="button"
                              className="scout-history-item"
                              onClick={() => onSelectConversation(conversation)}
                            >
                              <span>
                                {editingId === conversation.id ? (
                                  <input
                                    type="text"
                                    className="scout-history-title-input"
                                    value={draftTitle}
                                    autoFocus
                                    aria-label="Conversation title"
                                    onClick={(event) => event.stopPropagation()}
                                    onChange={(event) =>
                                      setDraftTitle(event.target.value)
                                    }
                                    onKeyDown={(event) => {
                                      if (event.key === 'Enter') {
                                        event.preventDefault();
                                        const nextTitle = draftTitle.trim();
                                        if (nextTitle) {
                                          onRenameConversation(
                                            conversation,
                                            nextTitle,
                                          );
                                        }
                                        setEditingId(null);
                                      }
                                      if (event.key === 'Escape') {
                                        setEditingId(null);
                                      }
                                    }}
                                    onBlur={() => {
                                      const nextTitle = draftTitle.trim();
                                      if (nextTitle) {
                                        onRenameConversation(
                                          conversation,
                                          nextTitle,
                                        );
                                      }
                                      setEditingId(null);
                                    }}
                                  />
                                ) : (
                                  <span className="scout-history-title">
                                    {conversation.title}
                                  </span>
                                )}
                                <time dateTime={conversation.updatedAt}>
                                  {formatUpdatedAt(conversation.updatedAt)}
                                </time>
                              </span>
                            </button>
                            <button
                              type="button"
                              className="scout-history-more"
                              title="Conversation options"
                              aria-label={`Options for ${conversation.title}`}
                              aria-expanded={openMenuId === conversation.id}
                              onClick={(event) => {
                                event.stopPropagation();
                                setOpenMenuId((current) =>
                                  current === conversation.id
                                    ? null
                                    : conversation.id,
                                );
                              }}
                              onMouseEnter={() =>
                                setOpenMenuId(conversation.id)
                              }
                            >
                              <Icon name="more" size={18} />
                            </button>
                            {openMenuId === conversation.id && (
                              <div
                                className="scout-history-menu"
                                role="menu"
                              >
                                <button
                                  type="button"
                                  role="menuitem"
                                  onClick={() => {
                                    setOpenMenuId(null);
                                    setEditingId(conversation.id);
                                    setDraftTitle(conversation.title);
                                  }}
                                >
                                  Rename
                                </button>
                                <button
                                  type="button"
                                  role="menuitem"
                                  className="scout-history-menu-delete"
                                  onClick={() => {
                                    setOpenMenuId(null);
                                    onDeleteConversation(conversation);
                                  }}
                                >
                                  Delete
                                </button>
                              </div>
                            )}
                          </div>
                        </li>
                      ))}
                    </ul>
                  </section>
                ),
            )}
          </div>
        </>
      )}
      {conversations.length > 0 && (
        <button
          type="button"
          className="scout-history-clear"
          onClick={onClearHistory}
        >
          Clear history
        </button>
      )}
    </section>
  );
}
