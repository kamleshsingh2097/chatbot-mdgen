import ScoutAvatar from './ScoutAvatar';

export default function LoadingIndicator({ status }) {
  return (
    <div className="scout-loading">
      <ScoutAvatar className="scout-avatar-tiny" />
      <div>
        <strong>Scout</strong>
        <div className="scout-loading-status" role="status" aria-live="polite">
          <span className="scout-spinner" />
          {status || 'Searching documentation…'}
        </div>
        <div className="scout-skeleton scout-skeleton-long" />
        <div className="scout-skeleton scout-skeleton-medium" />
        <div className="scout-skeleton scout-skeleton-short" />
      </div>
    </div>
  );
}
