import { useState } from "react";
import { portalById } from "../portals.js";

export default function PortalGate({ portal, error, onConnect }) {
  const [value, setValue] = useState("");
  const info = portalById(portal);

  const submit = (e) => {
    e.preventDefault();
    if (value.trim()) onConnect(value);
  };

  return (
    <div className="gate">
      <form onSubmit={submit} className="gate-card">
        <h2>Connect to the {info.label} portal</h2>
        <p>
          {info.blurb}. Enter the key your administrator set for this portal. It is kept only in this browser tab
          and is cleared when you close it.
        </p>
        <label htmlFor="portal-key">Portal key</label>
        <input
          id="portal-key"
          type="password"
          autoComplete="off"
          value={value}
          onChange={(e) => setValue(e.target.value)}
          aria-describedby={error ? "portal-key-error" : undefined}
          aria-invalid={error ? "true" : undefined}
        />
        {error && (
          <p id="portal-key-error" className="field-error" role="alert">
            {error}
          </p>
        )}
        <button type="submit" className="primary-btn" disabled={!value.trim()}>
          Connect
        </button>
      </form>
    </div>
  );
}
