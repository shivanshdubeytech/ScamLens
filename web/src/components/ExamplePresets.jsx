import { Sparkles } from "lucide-react";
import { cn } from "../lib/utils";
import { EXAMPLE_MESSAGES } from "../data/examples";

/**
 * Clickable preset example cards (FR4) to populate the message input quickly.
 */
export default function ExamplePresets({ selectedText, onSelectExample }) {
  return (
    <section aria-labelledby="examples-heading" className="space-y-3">
      <div className="flex items-center gap-2">
        <Sparkles className="h-4 w-4 text-indigo-600" />
        <h2 id="examples-heading" className="text-sm font-semibold text-slate-900">
          Try Example Messages
        </h2>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
        {EXAMPLE_MESSAGES.map((item) => {
          const isSelected = selectedText === item.text;
          const isScamSample = item.badgeType === "scam";

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectExample(item.text)}
              className={cn(
                "group text-left rounded-xl border p-3.5 transition focus:outline-none focus:ring-2 focus:ring-indigo-200",
                isSelected
                  ? "border-indigo-500 bg-indigo-50/50 shadow-sm"
                  : "border-slate-200 bg-white hover:border-slate-300 hover:bg-slate-50/80"
              )}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-slate-900 group-hover:text-indigo-700">
                  {item.title}
                </span>
                <span
                  className={cn(
                    "shrink-0 rounded-full px-2 py-0.5 text-[11px] font-medium",
                    isScamSample
                      ? "bg-rose-50 text-rose-700 border border-rose-200"
                      : "bg-emerald-50 text-emerald-700 border border-emerald-200"
                  )}
                >
                  {item.category}
                </span>
              </div>
              <p className="mt-1.5 line-clamp-2 text-xs text-slate-600">
                {item.text}
              </p>
            </button>
          );
        })}
      </div>
    </section>
  );
}
