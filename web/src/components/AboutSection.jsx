import { Info, Shield, Cpu, Eye, Lock } from "lucide-react";

const HIGHLIGHTS = [
  {
    icon: Cpu,
    title: "How It Screens Messages",
    description:
      "Normalizes links, phone numbers, and rupee amounts, then runs a TF-IDF + Logistic Regression classifier tuned for high scam recall (95.60% recall, 94.41% precision on test data).",
  },
  {
    icon: Eye,
    title: "Word-Level Explainability",
    description:
      "Highlights the exact English and Hinglish phrases (like KYC urgency, disconnection threats, or unverified links) pushing the risk score higher.",
  },
  {
    icon: Lock,
    title: "Zero-Retention Privacy",
    description:
      "Messages are processed strictly in memory and are never stored in a database, saved to disk, or written to server access logs.",
  },
];

/**
 * Informative About section explaining ScamLens purpose, methodology, and v0.1 scope.
 */
export default function AboutSection() {
  return (
    <section
      id="about"
      aria-labelledby="about-heading"
      className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm space-y-5"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex items-center gap-2">
            <Info className="h-4 w-4 text-indigo-600" />
            <h2 id="about-heading" className="text-base font-semibold text-slate-900">
              About ScamLens
            </h2>
          </div>
          <p className="text-sm text-slate-600 max-w-2xl">
            ScamLens helps everyday users and families quickly check suspicious English and Hinglish SMS or WhatsApp messages—such as fake bank KYC locks, electricity cutoff threats, UPI cashback lures, parcel customs fees, and part-time job traps—before clicking a link or sharing an OTP.
          </p>
        </div>

        <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1 text-xs font-medium text-indigo-700">
          <Shield className="h-3.5 w-3.5" />
          v0.1 • English &amp; Hinglish
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {HIGHLIGHTS.map(({ icon: Icon, title, description }) => (
          <div
            key={title}
            className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 space-y-2"
          >
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-100 text-indigo-700">
              <Icon className="h-4 w-4" />
            </div>
            <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
            <p className="text-xs leading-relaxed text-slate-600">{description}</p>
          </div>
        ))}
      </div>

      <p className="border-t border-slate-100 pt-3 text-xs text-slate-500">
        <strong>Scope &amp; Safety Note:</strong> Version 0.1 supports English and Romanized Hindi (Hinglish) text up to 1,000 characters (images, screenshots, and voice calls are not analyzed). Always verify urgent banking or utility alerts directly through your provider’s official app or helpline.
      </p>
    </section>
  );
}
