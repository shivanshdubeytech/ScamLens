/**
 * Split raw text into ordered plain and highlighted segments using API [start, end) offsets.
 * Never mutates or interprets HTML so React safely escapes all user text.
 */
export function buildHighlightSegments(text, suspiciousWords = []) {
  if (!text || typeof text !== "string") {
    return [];
  }

  if (!Array.isArray(suspiciousWords) || suspiciousWords.length === 0) {
    return [{ text, isHighlighted: false, weight: 0 }];
  }

  // Sort ascending by start offset so slicing progresses strictly left-to-right
  const validSpans = suspiciousWords
    .filter(
      (item) =>
        item &&
        Number.isInteger(item.start) &&
        Number.isInteger(item.end) &&
        item.start >= 0 &&
        item.end > item.start &&
        item.end <= text.length
    )
    .sort((a, b) => a.start - b.start);

  const segments = [];
  let cursor = 0;

  for (const span of validSpans) {
    // Skip defensively if a span overlaps an earlier segment
    if (span.start < cursor) {
      continue;
    }
    if (span.start > cursor) {
      segments.push({
        text: text.slice(cursor, span.start),
        isHighlighted: false,
        weight: 0,
      });
    }
    segments.push({
      text: text.slice(span.start, span.end),
      isHighlighted: true,
      weight: typeof span.weight === "number" ? span.weight : 0,
    });
    cursor = span.end;
  }

  if (cursor < text.length) {
    segments.push({
      text: text.slice(cursor),
      isHighlighted: false,
      weight: 0,
    });
  }

  return segments;
}
