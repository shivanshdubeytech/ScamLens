import { clsx } from "clsx";
import { twMerge } from "tailwind-merge";

/** Merge Tailwind classes conditionally without conflicting overrides. */
export function cn(...inputs) {
  return twMerge(clsx(inputs));
}
