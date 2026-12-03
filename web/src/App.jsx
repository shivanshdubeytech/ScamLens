import { useState } from "react";
import { ShieldCheck, Lock, AlertCircle, X } from "lucide-react";
import MessageForm from "./components/MessageForm";
import ExamplePresets from "./components/ExamplePresets";
import ResultCard from "./components/ResultCard";
import AboutSection from "./components/AboutSection";
import { predictMessage } from "./lib/api";

export default function App() {
  const [message, setMessage] = useState("");
  const [result, setResult] = useState(null);
  const [analyzedText, setAnalyzedText] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState(null);

  const handleChangeMessage = (nextText) => {
    setMessage(nextText);
    if (error) {
      setError(null);
    }
    if (result) {
      setResult(null);
      setAnalyzedText("");
    }
  };

  const handleClear = () => {
    setMessage("");
    setResult(null);
    setAnalyzedText("");
    setError(null);
  };

  const handleSelectExample = (exampleText) => {
    setMessage(exampleText);
    setResult(null);
    setAnalyzedText("");
    setError(null);
  };

  const handleAnalyze = async (textToAnalyze) => {
    setIsLoading(true);
    setError(null);
    try {
      const response = await predictMessage(textToAnalyze);
      setAnalyzedText(textToAnalyze);
      setResult(response);
    } catch (err) {
      setResult(null);
      setAnalyzedText("");
      setError(err?.message || "Something went wrong while analyzing the message.");
    } finally {
      setIsLoading(false);
    }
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

          <div className="flex items-center gap-3">
            <a
              href="#about"
              className="text-xs font-medium text-slate-600 hover:text-indigo-600 transition"
            >
              About
            </a>
            <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700">
              <Lock className="h-3.5 w-3.5" />
              Zero-Retention Privacy
            </span>
          </div>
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
            isLoading={isLoading}
          />
        </section>

        {/* Dismissible Error Banner */}
        {error && (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800"
          >
            <div className="flex items-start gap-2.5">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <p>{error}</p>
            </div>
            <button
              type="button"
              onClick={() => setError(null)}
              aria-label="Dismiss error"
              className="rounded-md p-1 text-rose-600 hover:bg-rose-100 transition"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        )}

        {/* Loading Skeleton */}
        {isLoading && (
          <section
            aria-label="Analyzing message"
            className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-4 animate-pulse"
          >
            <div className="flex items-center justify-between">
              <div className="h-6 w-44 rounded-full bg-slate-200" />
              <div className="h-7 w-16 rounded-md bg-slate-200" />
            </div>
            <div className="h-2.5 w-full rounded-full bg-slate-100" />
            <div className="h-20 w-full rounded-xl bg-slate-100" />
          </section>
        )}

        {!isLoading && result && (
          <ResultCard analyzedText={analyzedText} result={result} />
        )}

        <ExamplePresets
          selectedText={message}
          onSelectExample={handleSelectExample}
        />

        <AboutSection />
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        ScamLens v0.1 — Messages are analyzed in memory and never saved or logged.
      </footer>
    </div>
  );
}
