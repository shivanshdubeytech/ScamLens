import { ShieldCheck, Lock } from "lucide-react";

export default function App() {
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

      {/* Main Content Shell */}
      <main className="mx-auto w-full max-w-4xl flex-1 px-4 py-8">
        <section className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
          <h2 className="text-base font-semibold text-slate-900">
            Check a suspicious message
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Paste an English or Hinglish message (KYC alerts, electricity bill warnings, UPI cashback offers, or delivery updates) to inspect risk score and suspicious words.
          </p>
          <div className="mt-6 rounded-xl border border-dashed border-slate-300 bg-slate-50 p-6 text-center text-sm text-slate-500">
            Message input, example cards, and word highlighter will be connected in Tasks M6.2–M6.4.
          </div>
        </section>
      </main>

      {/* Footer */}
      <footer className="border-t border-slate-200 bg-white py-4 text-center text-xs text-slate-500">
        ScamLens v0.1 — Messages are analyzed in memory and never saved or logged.
      </footer>
    </div>
  );
}
