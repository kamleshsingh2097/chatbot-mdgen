import ScoutAvatar from './ScoutAvatar';

export default function ChatLauncher({ onOpen }) {
  return (
    <div className="scout-launcher-wrap">
      <button
        className="scout-launcher"
        onClick={onOpen}
        aria-label="Open Scout docs assistant"
      >
        <ScoutAvatar className="scout-avatar-small" />
        <span>Ask Scout</span>
      </button>
    </div>
  );
}
