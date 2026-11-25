export default function StatusBar({ message }) {
  return (
    <div className="statusbar" role="status" aria-live="polite">
      {message && (
        <>
          <span className="pulse" aria-hidden="true" />
          <span>{message}</span>
        </>
      )}
    </div>
  );
}
