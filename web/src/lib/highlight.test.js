import test from "node:test";
import assert from "node:assert/strict";
import { buildHighlightSegments } from "./highlight.js";

test("sorts weight-ordered API spans left-to-right and reconstructs exact original text", () => {
  const raw = "Dear customer, update KYC immediately at http://bit.ly/sbi-pan";
  // Returned weight-descending (URL first, then immediately, then KYC)
  const spans = [
    { word: "http://bit.ly/sbi-pan", weight: 1.2, start: 41, end: 62 },
    { word: "immediately", weight: 0.35, start: 26, end: 37 },
    { word: "KYC", weight: 0.27, start: 22, end: 25 },
  ];

  const segments = buildHighlightSegments(raw, spans);
  const reconstructed = segments.map((s) => s.text).join("");
  assert.equal(reconstructed, raw);

  const highlightedWords = segments
    .filter((s) => s.isHighlighted)
    .map((s) => s.text);
  assert.deepEqual(highlightedWords, ["KYC", "immediately", "http://bit.ly/sbi-pan"]);
});

test("handles empty suspicious words and invalid/out-of-bounds spans safely", () => {
  const raw = "Hey ok I am going home";
  assert.deepEqual(buildHighlightSegments(raw, []), [
    { text: raw, isHighlighted: false, weight: 0 },
  ]);

  // Out-of-bounds and overlapping spans should be ignored defensively
  const badSpans = [
    { word: "Hey", weight: 0.4, start: 0, end: 3 },
    { word: "overlap", weight: 0.2, start: 1, end: 5 },
    { word: "oob", weight: 0.9, start: 10, end: 999 },
  ];
  const segments = buildHighlightSegments(raw, badSpans);
  assert.equal(segments.map((s) => s.text).join(""), raw);
  assert.equal(segments.filter((s) => s.isHighlighted).length, 1);
});

test("handles empty or null text", () => {
  assert.deepEqual(buildHighlightSegments("", []), []);
  assert.deepEqual(buildHighlightSegments(null, []), []);
});
