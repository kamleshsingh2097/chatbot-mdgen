
import React from 'react';
import { createRoot } from 'react-dom/client';
import App from './App.jsx';
import appStyles from './App.css?inline';
import scoutWidgetStyles from './components/ScoutWidget/ScoutWidget.css?inline';

const elementName = 'scout-docs-assistant';
const styles = `:host { all: initial; display: block; }\n${appStyles}\n${scoutWidgetStyles}`;

class ScoutDocsAssistantElement extends HTMLElement {
  constructor() {
    super();
    this.reactRoot = null;
  }

  connectedCallback() {
    if (this.reactRoot) return;

    const shadowRoot = this.shadowRoot || this.attachShadow({ mode: 'open' });
    let mountNode = shadowRoot.querySelector('#root');

    if (!mountNode) {
      const style = document.createElement('style');
      style.textContent = styles;
      mountNode = document.createElement('div');
      mountNode.id = 'root';
      shadowRoot.append(style, mountNode);
    }

    this.reactRoot = createRoot(mountNode);
    this.reactRoot.render(
      <React.StrictMode>
        <App />
      </React.StrictMode>,
    );
  }

  disconnectedCallback() {
    this.reactRoot?.unmount();
    this.reactRoot = null;
  }
}

if (!customElements.get(elementName)) {
  customElements.define(elementName, ScoutDocsAssistantElement);
}
