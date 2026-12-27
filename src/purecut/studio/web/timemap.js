// Intervals are half-open. At a splice the next row owns the first frame.
export function containing(rows, key, time) {
  let lo = 0,
    hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid][key][1] <= time) lo = mid + 1;
    else hi = mid;
  }
  const row = rows[lo];
  return row && row[key][0] <= time ? row : null;
}

export function timeMap({ map, removed, source }) {
  const kept = map.filter((row) => row.src);
  const end = map.at(-1)?.out[1] ?? 0;
  function fromSource(t) {
    const src = clamp(t, 0, source.duration);
    const row = containing(kept, 'src', src);
    const cut = row ? null : containing(removed, 'src', src);
    return { src, out: row ? row.out[0] + (src - row.src[0]) : (cut?.out_at ?? end), cut };
  }
  function fromOutput(t) {
    const out = clamp(t, 0, end);
    const row = containing(map, 'out', out);
    const card = row?.kind === 'card' ? row : null;
    const src = !row ? source.duration : card ? card.at : row.src[0] + (out - row.out[0]);
    return { src, out, card };
  }
  return { fromSource, fromOutput, end };
}

// The left picture normally shows the original itself: one clock for both.
export const sameClock = {
  fromSource: (t) => ({ src: t, out: t, cut: null }),
  fromOutput: (t) => ({ src: t, out: t, card: null }),
};

export const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
export function time(seconds) {
  const ms = Math.round(Math.max(0, seconds) * 1000);
  const two = (n) => String(Math.floor(n) % 60).padStart(2, '0');
  return `${Math.floor(ms / 3600000)}:${two(ms / 60000)}:${two(ms / 1000)}.${String(ms % 1000).padStart(3, '0')}`;
}
export function parseTime(text) {
  const clean = text.trim().replace(',', '.');
  if (!/^(?:\d+:){0,2}\d+(?:\.\d+)?$/.test(clean)) return NaN;
  const parts = clean.split(':').map(Number);
  if (parts.slice(1).some((n) => n >= 60)) return NaN;
  return parts.reduce((a, b) => a * 60 + b, 0);
}
