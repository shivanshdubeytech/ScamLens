import { useState } from "react";
import { ShieldCheck, Lock } from "lucide-react";
import MessageForm from "./components/MessageForm";
import ExamplePresets from "./components/ExamplePresets";
import ResultCard from "./components/ResultCard";

export default function App() {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [analyzedText, setAnalyzedText] = useState("");

  const handleChangeMessage = (nextText) => {
    setMessage(nextText);
    if (result) {
      setResult(null);
      setAnalyzedText("");
    }
  };

  const handleClear = () => {
    setMessage("");
    setResult(null);
    setAnalyzedText("");
  };

  const handleSelectExample = (exampleText) => {
    setMessage(exampleText);
    setResult(null);
    setAnalyzedText("");
  };

  const handleAnalyze = () => {
    // Live FastAPI fetch client, loading spinner, and error states wired in Task M6.4
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 flex flex-col">
      {/* Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-4xl px-4 py-4 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
              <ShieldCheck className="h-6 w-6" />
            </div>
            <div>
              <h1 className="text-lg font-bold tracking-tight text-slate-900">
                ScamLens
              </h1>
              <p className="text-xs text-slate-500">
                Explainable Indian SMS &amp; WhatsApp Scam Detector
              </p>
            </div>
          </div>

          <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
            <Lock className="h-3.5 w-3.5" />
            Zero-Retention Privacy
          </span>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto w-full max-w-4xl flex-1 px-4 py-8 space-y-6">
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <MessageForm
            message={message}
            onChange={handleChangeMessage}
            onSubmit={handleAnalyze}
            onClear={handleClear}
          />
        </section>

        {result && <ResultCard analyzedText={analyzedText} result={result} />}

        <ExamplePresets
          selectedText={message}
          onSelectExample={handleSelectExample}
        />
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        ScamLens v0.1 — Messages are analyzed in memory and never saved or logged.
      </footer>
    </div>
  );
}
