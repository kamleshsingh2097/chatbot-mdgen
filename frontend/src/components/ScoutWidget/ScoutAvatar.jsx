export default function ScoutAvatar({ className = '' }) {
  return (
    <img
      className={`scout-avatar ${className}`.trim()}
      src="/scout-avatar.png"
      alt=""
      aria-hidden="true"
    />
  );
}
