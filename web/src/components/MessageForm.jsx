import { Search, RotateCcw } from "lucide-react";
import { cn } from "../lib/utils";
import { MAX_MESSAGE_LENGTH } from "../data/examples";

/**
 * Controlled SMS/WhatsApp message input form with character limit feedback.
 */
export default function MessageForm({
  message,
  onChange,
  onSubmit,
  onClear,
  isLoading = false,
}) {
  const charCount = message.length;
  const isTooLong = charCount > MAX_MESSAGE_LENGTH;
  const isEmpty = message.trim().length === 0;
  const canSubmit = !isEmpty && !isTooLong && !isLoading;

  const handleSubmit = (event) => {
    event.preventDefault();
    if (canSubmit && onSubmit) {
      onSubmit(message);
    }
  };

  return (
    <form onSubmit={handleSubmit} className="space-y-3">
      <div className="flex items-center justify-between">
        <label
          htmlFor="message-input"
          className="text-sm font-semibold text-slate-900"
        >
          Paste SMS or WhatsApp Message
        </label>
        <span
          className={cn(
            "text-xs font-medium tabular-nums",
            isTooLong ? "text-rose-600" : "text-slate-500"
          )}
        >
          {charCount} / {MAX_MESSAGE_LENGTH}
        </span>
      </div>

      <textarea
        id="message-input"
        rows={5}
        value={message}
        onChange={(e) => onChange(e.target.value)}
        placeholder="Paste a suspicious English or Hinglish message here..."
        className={cn(
          "w-full rounded-xl border bg-slate-50/70 px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:bg-white focus:outline-none focus:ring-2 transition",
          isTooLong
            ? "border-rose-400 focus:border-rose-500 focus:ring-rose-200"
            : "border-slate-300 focus:border-indigo-500 focus:ring-indigo-100"
        )}
      />

      {isTooLong && (
        <p className="text-xs font-medium text-rose-600" role="alert">
          Message exceeds the {MAX_MESSAGE_LENGTH}-character limit. Please shorten it before analyzing.
        </p>
      )}

      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
        <button
          type="button"
          onClick={onClear}
          disabled={charCount === 0 || isLoading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm font-medium text-slate-700 hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-45 transition"
        >
          <RotateCcw className="h-4 w-4" />
          Clear
        </button>

        <button
          type="submit"
          disabled={!canSubmit}
          className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50 transition"
        >
          <Search className="h-4 w-4" />
          {isLoading ? "Analyzing..." : "Analyze Message"}
        </button>
      </div>
    </form>
  );
}
