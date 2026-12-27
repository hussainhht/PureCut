import { $, api, error } from './ui.js';
import { time } from './timemap.js';

export const tracks = {
  video: ['Shots', '#9ba4b4', '#596477'],
  waveform: ['Waveform', '#98b4c6', '#476d85'],
  changes: ['Changes', '#f0f1f4', '#1f2937'],
  removal: ['Removal', '#ef4444', '#b91c1c'],
  nudity: ['Nudity', '#b2a2dd', '#7352ac'],
  intimacy: ['Intimacy', '#d4a1bc', '#995076'],
  violence: ['Violence', '#daab70', '#8e571d'],
  profanity: ['Profanity', '#75c3b4', '#286e60'],
  subtitles: ['Subtitles', '#8aaee2', '#365e99'],
  cards: ['Story cards', '#b4c998', '#537131'],
  uncertain: ['Uncertain', '#dec477', '#795d12'],
  feedback: ['Feedback', '#85c7dd', '#206783'],
};

export function painter(ctx, state) {
  const canvas = $('chart');
  // Keep the playhead independent of the expensive waveform and region pass.
  const overview = document.createElement('canvas');
  const layer = document.createElement('canvas');
  const g = layer.getContext('2d');
  const screen = canvas.getContext('2d');
  const duration = ctx.job.source.duration;
  const waves = {};
  let palette,
    line,
    ink,
    red,
    muted,
    dpr,
    hits = [];
  const x = (t) => ((t - state.left) * state.w) / state.span;
  const full = (t) => (t * state.w) / duration;
  const top = (i) => state.ruler + i * state.row;
  const rect = (a, b, w, h, c) => {
    g.fillStyle = c;
    g.fillRect(a, b, w, h);
  };

  async function waveform(which) {
    if (waves[which] || !ctx.available[which]) return;
    waves[which] = { state: 'working' };
    try {
      do {
        const m = ctx.media[which];
        waves[which] = await api(`/api/jobs/${m.job}/waveform?which=${m.which}&track=0&render=${m.render || ''}`);
        if (waves[which].state === 'working') await new Promise((resolve) => setTimeout(resolve, 900));
      } while (waves[which].state === 'working');
    } catch (err) {
      waves[which] = {};
      error(err);
    }
    draw();
  }
  function audio(y, h, color) {
    const which = ctx.player.sound;
    const wave = waves[which];
    if (!wave?.peaks?.length) {
      g.fillStyle = muted;
      g.fillText(wave?.state === 'working' ? 'Reading audio…' : 'No waveform', 6, y + h / 2 + 4);
      return;
    }
    const { rate, peaks } = wave;
    const seconds = state.span / state.w;
    for (let a = 0; a < state.w; a++) {
      let t = state.left + seconds * a;
      const { out, cut } = (which === 'output' ? ctx.map : ctx.left).fromSource(t);
      if (cut) continue;
      t = out;
      let peak = 0;
      if (t * rate >= peaks.length) break;
      for (let k = Math.floor(t * rate); k < Math.ceil((t + seconds) * rate); k++)
        peak = Math.max(peak, peaks[k] || 0);
      const size = Math.max(1, ((h - 1) * peak) / 255);
      rect(a, y + (h - size) / 2, 1, size, color);
    }
  }
  const patterns = new Map();
  function hatch(a, y, width, height, color, step, dir = 1) {
    const key = [color, step, dir].join('/');
    if (!patterns.has(key)) {
      const tile = document.createElement('canvas');
      tile.width = tile.height = step;
      const pen = tile.getContext('2d');
      pen.strokeStyle = color;
      for (const k of [-step, 0, step]) {
        pen.moveTo(k, 0);
        pen.lineTo(k + step * dir, step);
      }
      pen.stroke();
      patterns.set(key, g.createPattern(tile, 'repeat'));
    }
    rect(a, y, width, height, patterns.get(key));
  }
  function ruler() {
    const { left, span, w, h, mini, ruler } = state;
    const min = (84 * span) / w;
    const unit =
      [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600].find(
        (n) => n >= min,
      ) || 7200;
    for (let k = Math.floor(left / unit) * 5; (k * unit) / 5 <= left + span; k++) {
      const t = (k * unit) / 5,
        a = Math.round(x(t));
      if (k % 5) rect(a, ruler - 4, 1, 4, line);
      else {
        rect(a, 0, 1, h - mini, line);
        g.fillStyle = muted;
        const stamp = time(t);
        g.fillText(unit < 1 ? stamp : stamp.split('.')[0], a + 5, 15);
      }
    }
  }
  function region(item, row, y, h, color) {
    const [start, end] = item.src;
    if (end < state.left || start > state.left + state.span) return;
    const a = Math.max(-4, x(start)),
      b = Math.min(state.w + 4, x(end)),
      w = Math.max(3, b - a);
    const active = item === ctx.selection || item === state.cursor;
    hits.push({ item, row, a, b: a + w, y, h });
    if (row === 'uncertain') {
      const kind = item.status;
      if (kind === 'candidate' || kind === 'rejected') {
        g.setLineDash(kind === 'candidate' ? [2, 2] : []);
        g.strokeStyle = color;
        g.strokeRect(a + 0.5, y + 0.5, w - 1, h - 1);
        if (kind === 'rejected') rect(a, y + h / 2, w, 1, color);
        g.setLineDash([]);
      } else if (kind === 'provisional' || kind === 'pending') {
        hatch(a, y, w, h, color, 4, kind === 'pending' ? 1 : -1);
        rect(a, kind === 'pending' ? y : y + h - 1, w, 1, color);
      } else rect(a, y, w, h, color);
    } else if (item.status === 'lighter') {
      g.strokeStyle = color;
      g.strokeRect(a + 0.5, y + 0.5, w - 1, h - 1);
      hatch(a, y, w, h, color, 6);
    } else {
      g.globalAlpha = item.state === 'resolved' ? 0.45 : w > 50 ? 1 : 0.85;
      rect(a, y, w, h, color);
      g.globalAlpha = 1;
      if (row === 'removal' || item === ctx.draft) hatch(a, y, w, h, line, 5);
      if (w > 50 && item.id && item.state !== 'resolved') {
        g.fillStyle = palette === 1 ? '#0b0b0d' : '#fff';
        g.fillText(item.id, a + 5, y + h / 2 + 4);
      }
    }
    if (active) {
      g.strokeStyle = red;
      g.lineWidth = 2;
      g.strokeRect(a - 1, y - 1, w + 2, h + 2);
      g.lineWidth = 1;
    }
    if (item === ctx.draft) {
      for (const t of item.src) rect(x(t) - 2, y - 2, 4, h + 4, ink);
    }
  }
  function draw() {
    const { w, h, mini, ruler: rh, row, rows } = state;
    if (!w || !h || $('tracks').hidden) return;
    dpr = window.devicePixelRatio || 1;
    const style = getComputedStyle(document.documentElement);
    const color = (key) => style.getPropertyValue('--' + key).trim();
    palette = document.documentElement.dataset.theme === 'light' ? 2 : 1;
    [line, ink, red, muted] = ['line', 'fg', 'c-red', 'muted'].map(color);
    for (const el of [layer, canvas]) {
      if (el.width !== Math.round(w * dpr)) el.width = Math.round(w * dpr);
      if (el.height !== Math.round(h * dpr)) el.height = Math.round(h * dpr);
    }
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.font = '12px Mono, monospace';
    rect(0, 0, w, h, color('bg'));
    hits = [];
    ruler();
    for (const {
      src: [a, b],
    } of ctx.job.removed) {
      const start = Math.max(x(a), 0),
        end = Math.min(w, x(b));
      if (end <= start) continue;
      g.globalAlpha = 0.07;
      rect(start, rh, end - start, h - rh - mini, red);
      g.globalAlpha = 0.32;
      hatch(start, rh, end - start, h - rh - mini, red, 8);
      g.globalAlpha = 1;
    }
    rows.forEach((id, i) => {
      const y = top(i),
        c = tracks[id][palette];
      rect(0, Math.round(y), w, 1, line);
      if (state.muted.has(id)) return;
      if (id === 'waveform') audio(y + 1, row - 2, c);
      if (id === 'video') {
        g.globalAlpha = 0.25;
        rect(0, y + 4, w, row - 7, c);
        g.globalAlpha = 1;
        for (const shot of ctx.job.shots) {
          if (shot > state.left + state.span) break;
          if (shot >= state.left) rect(x(shot), y + 4, 1, row - 7, c);
        }
      }
      const data = id === 'feedback' ? ctx.items : state.byTrack[id] || [];
      for (const item of data) region(item, id, y + 4, row - 7, c);
      if (id === 'feedback' && ctx.draft) region(ctx.draft, id, y + 4, row - 7, c);
    });
    const y = h - mini;
    rect(0, y, w, 1, line);
    if (overview.items !== state.filtered || overview.width !== layer.width || overview.palette !== palette) {
      overview.width = layer.width;
      overview.height = Math.round(mini * dpr);
      overview.items = state.filtered;
      overview.palette = palette;
      const strip = overview.getContext('2d');
      strip.scale(dpr, dpr);
      for (const item of state.filtered) {
        const [a, b] = item.src;
        strip.fillStyle = tracks[item.track]?.[palette] || muted;
        strip.fillRect(full(a), 6, Math.max(2, full(b - a)), mini - 12);
      }
    }
    g.drawImage(overview, 0, y, w, mini);
    const a = full(state.left),
      b = full(state.left + state.span);
    g.globalAlpha = 0.62;
    rect(0, y, a, mini, color('bg'));
    rect(b, y, w - b, mini, color('bg'));
    g.globalAlpha = 1;
    g.strokeStyle = muted;
    g.strokeRect(a + 0.5, y + 2.5, Math.max(2, b - a - 1), mini - 5);
    head();
  }
  function head() {
    if (!layer.width || !dpr || $('tracks').hidden) return;
    const a = Math.round(x(ctx.player.pos.src));
    screen.setTransform(1, 0, 0, 1, 0, 0);
    screen.drawImage(layer, 0, 0);
    screen.setTransform(dpr, 0, 0, dpr, 0, 0);
    screen.fillStyle = red;
    screen.fillRect(a - 1, 0, 2, state.h - state.mini);
    screen.fillRect(full(ctx.player.pos.src) - 1, state.h - state.mini, 2, state.mini);
    screen.beginPath();
    screen.moveTo(a - 6, 0);
    screen.lineTo(a + 6, 0);
    screen.lineTo(a + 6, 8);
    screen.lineTo(a, 14);
    screen.lineTo(a - 6, 8);
    screen.fill();
  }
  return { draw, head, x, waveform, hits: () => hits };
}
