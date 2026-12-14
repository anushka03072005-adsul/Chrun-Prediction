import { Component, type ErrorInfo, type ReactNode } from "react";

/** Shows a readable message instead of a blank screen if a page crashes while rendering. */
export class ErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("Page crashed:", error, info.componentStack);
  }

  render() {
    if (!this.state.error) return this.props.children;
    return (
      <div role="alert" className="rounded-xl border border-critical/40 bg-critical/10 p-5 text-sm">
        <p className="font-semibold">
          <span aria-hidden>⚠ </span>This page hit an error.
        </p>
        <p className="mt-1 text-ink-2">{this.state.error.message}</p>
        <button
          onClick={() => location.reload()}
          className="mt-3 rounded-md border border-line bg-surface px-3 py-1 text-xs font-medium"
        >
          Reload
        </button>
      </div>
    );
  }
}
