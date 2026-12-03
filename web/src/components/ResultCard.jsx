import { ShieldAlert, ShieldCheck, Clock, Info } from "lucide-react";
import { cn } from "../lib/utils";
import { buildHighlightSegments } from "../lib/highlight";

/**
 * Displays verdict badge, confidence gauge, and inline highlighted suspicious tokens (FR3).
 */
export default function ResultCard({ analyzedText, result }) {
  if (!result) {
    return null;
  }

  const isScam = Boolean(result.is_scam);
  const confidencePct = Math.round((result.confidence ?? 0) * 100);
  const suspiciousWords = result.suspicious_words ?? [];
  const segments = buildHighlightSegments(analyzedText, suspiciousWords);

  return (
    <section
      aria-live="polite"
      className={cn(
        "rounded-2xl border bg-white p-6 shadow-sm space-y-5",
        isScam ? "border-rose-200" : "border-emerald-200"
      )}
    >
      {/* Verdict Header & Confidence Score */}
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div
            className={cn(
              "flex h-11 w-11 items-center justify-center rounded-xl",
              isScam
                ? "bg-rose-100 text-rose-700"
                : "bg-emerald-100 text-emerald-700"
            )}
          >
            {isScam ? (
              <ShieldAlert className="h-6 w-6" />
            ) : (
              <ShieldCheck className="h-6 w-6" />
            )}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span
                className={cn(
                  "inline-flex items-center rounded-full px-3 py-0.5 text-sm font-bold",
                  isScam
                    ? "bg-rose-600 text-white"
                    : "bg-emerald-600 text-white"
                )}
              >
                {result.label}
              </span>
              <span className="text-sm font-medium text-slate-700">
                {isScam
                  ? "Suspicious scam patterns detected"
                  : "No significant scam threat detected"}
              </span>
            </div>
            <p className="mt-0.5 text-xs text-slate-500">
              {isScam
                ? "Avoid clicking links, calling unverified numbers, or sharing OTPs/UPI PINs."
                : "Still verify sender details before transferring money or sharing sensitive info."}
            </p>
          </div>
        </div>

        <div className="text-right">
          <p className="text-xs font-medium uppercase tracking-wide text-slate-500">
            Scam Risk Score
          </p>
          <p
            className={cn(
              "text-2xl font-bold tabular-nums",
              isScam ? "text-rose-700" : "text-emerald-700"
            )}
          >
            {confidencePct}%
          </p>
        </div>
      </div>

      {/* Confidence Gauge Bar */}
      <div className="space-y-1.5">
        <div
          role="progressbar"
          aria-label="Scam confidence percentage"
          aria-valuenow={confidencePct}
          aria-valuemin={0}
          aria-valuemax={100}
          className="h-2.5 w-full overflow-hidden rounded-full bg-slate-100"
        >
          <div
            className={cn(
              "h-full rounded-full transition-all duration-300",
              isScam ? "bg-rose-600" : "bg-emerald-500"
            )}
            style={{ width: `${Math.min(100, Math.max(0, confidencePct))}%` }}
          />
        </div>
      </div>

      {/* Inline Highlighted Message */}
      <div className="space-y-2">
        <div className="flex items-center justify-between text-xs text-slate-500">
          <span className="font-semibold uppercase tracking-wide text-slate-700">
            Analyzed Message Breakdown
          </span>
          {suspiciousWords.length > 0 && (
            <span className="inline-flex items-center gap-1">
              <Info className="h-3.5 w-3.5" />
              Hover highlighted words for risk weight
            </span>
          )}
        </div>

        <div className="rounded-xl border border-slate-200 bg-slate-50 p-4 text-sm leading-relaxed text-slate-800 whitespace-pre-wrap break-words">
          {segments.map((seg, idx) =>
            seg.isHighlighted ? (
              <mark
                key={`${idx}-${seg.text}`}
                title={`Suspicion weight: +${seg.weight.toFixed(2)}`}
                className={cn(
                  "rounded px-1 py-0.5 font-semibold cursor-help",
                  isScam
                    ? "bg-rose-200/80 text-rose-950 underline decoration-rose-500 decoration-2 underline-offset-2"
                    : "bg-amber-200/70 text-amber-950"
                )}
              >
                {seg.text}
              </mark>
            ) : (
              <span key={`${idx}-plain`}>{seg.text}</span>
            )
          )}
        </div>
      </div>

      {/* Ranked Suspicious Word Chips */}
      {suspiciousWords.length > 0 ? (
        <div className="space-y-2">
          <p className="text-xs font-semibold uppercase tracking-wide text-slate-600">
            Top Flagged Signals
          </p>
          <div className="flex flex-wrap gap-2">
            {suspiciousWords.map((item, idx) => (
              <span
                key={`${item.word}-${item.start}-${idx}`}
                className={cn(
                  "inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium",
                  isScam
                    ? "border-rose-200 bg-rose-50 text-rose-800"
                    : "border-amber-200 bg-amber-50 text-amber-800"
                )}
              >
                <span>{item.word}</span>
                <span className="text-[11px] opacity-75 tabular-nums">
                  +{Number(item.weight).toFixed(2)}
                </span>
              </span>
            ))}
          </div>
        </div>
      ) : (
        <p className="text-xs text-slate-500">
          No suspicious keywords or high-risk links detected in this text.
        </p>
      )}

      {/* Latency Metadata */}
      {typeof result.processing_time_ms === "number" && (
        <div className="flex items-center justify-end gap-1.5 border-t border-slate-100 pt-3 text-xs text-slate-400">
          <Clock className="h-3.5 w-3.5" />
          <span>Analyzed in {result.processing_time_ms.toFixed(1)} ms</span>
        </div>
      )}
    </section>
  );
}
