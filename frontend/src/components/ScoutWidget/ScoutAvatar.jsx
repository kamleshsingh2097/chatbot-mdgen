import scoutAvatar from '../../assets/scout-avatar.png';

export default function ScoutAvatar({ className = '' }) {
  return (
    <img
      className={`scout-avatar ${className}`.trim()}
      src={scoutAvatar}
      alt=""
      aria-hidden="true"
    />
  );
}
