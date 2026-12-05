import { Component, type ErrorInfo, type ReactNode } from "react";
import { AlertTriangle, RefreshCw } from "lucide-react";

interface Props {
  children: ReactNode;
}

interface State {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, message: error.message || "Unexpected rendering error" };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("MediXAI UI error:", error, info.componentStack);
  }

  handleReset = () => {
    this.setState({ hasError: false, message: "" });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="surface-card p-8 text-center max-w-lg mx-auto my-12">
          <div className="mx-auto mb-4 flex h-11 w-11 items-center justify-center rounded-xl border border-red-500/30 bg-red-500/10 text-red-500">
            <AlertTriangle size={20} />
          </div>
          <h2 className="font-display text-lg font-semibold text-foreground">Workspace Error</h2>
          <p className="mt-2 text-sm text-muted-foreground">{this.state.message}</p>
          <button type="button" onClick={this.handleReset} className="btn-primary mt-5">
            <RefreshCw size={14} />
            Reload View
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
