import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import "./index.css";
import App from "./App";
import { Component, type ReactNode } from "react";

class Boundary extends Component<{ children: ReactNode }, { err?: string }> {
  state: { err?: string } = {};
  static getDerivedStateFromError(e: Error) { return { err: e.message }; }
  render() {
    return this.state.err ? (
      <div className="fatal"><p>The page hit an error ({this.state.err}). <button className="btn" onClick={() => location.reload()}>Reload the page</button></p></div>
    ) : this.props.children;
  }
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <Boundary>
      <App />
    </Boundary>
  </StrictMode>,
);
