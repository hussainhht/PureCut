import { $, api, error, pressed, toast } from './ui.js';
import { clamp } from './timemap.js';

export function areas(ctx) {
  const el = $('overlay'),
    video = $('source');
  let regions = [],
    drawing = false,
    drag,
    token = 0;
  function fit() {
    const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
    if (!Number.isFinite(scale)) return;
    el.style.width = video.videoWidth * scale + 'px';
    el.style.height = video.videoHeight * scale + 'px';
  }
  new ResizeObserver(fit).observe(video);
  video.addEventListener('loadedmetadata', fit);

  function boxAt(keys, t) {
    const i = keys.findIndex((k) => k[0] >= t);
    if (i <= 0) return keys.at(i).slice(1);
    const a = keys[i - 1],
      b = keys[i],
      f = (t - a[0]) / (b[0] - a[0]);
    return a.slice(1).map((n, j) => n + f * (b[j + 1] - n));
  }
  function box(coords, shape, edit = false) {
    const [x, y, w, h] = coords.map((n) => n * 100 + '%');
    const grips = edit ? ['nw', 'ne', 'sw', 'se'].map((c) => `<i data-grip="${c}"></i>`).join('') : '';
    return `<div class="outlineBox ${shape}" style="left:${x};top:${y};width:${w};height:${h}">${grips}</div>`;
  }
  function paint(t = ctx.player.pos.src) {
    let html = '';
    for (const r of regions) {
      if (r.start <= t && t < r.end && r.keyframes.length) html += box(boxAt(r.keyframes, t), r.shape);
    }
    const mark = ctx.draft?.region;
    if (mark && (drawing || Math.abs(t - mark.t) < 0.05)) html += box(mark.box, 'mark', drawing);
    if (html || el.childElementCount) el.innerHTML = html;
  }
  function clear() {
    token++;
    regions = [];
    drawing = false;
    el.classList.remove('drawing');
    el.replaceChildren();
  }
  async function show(item) {
    const active = $('show').ariaPressed !== 'true';
    clear();
    pressed($('show'), active);
    if (!active) return;
    if (ctx.player.view === 'output') ctx.player.switchTo('source');
    const current = token;
    try {
      const data = await api(ctx.base + '/regions/' + encodeURIComponent(item.id) + ctx.query);
      if (current !== token) return;
      regions = data.regions;
      if (!regions.length) toast('No areas recorded for this edit');
      paint();
    } catch (err) {
      error(err);
    }
  }
  function draw() {
    drawing = !drawing;
    pressed($('draw'), drawing);
    $('drawHelp').hidden = !drawing;
    el.classList.toggle('drawing', drawing);
    if (drawing) {
      ctx.player.pause();
      ctx.player.switchTo('source');
      if (ctx.draft.region) ctx.player.seek(ctx.draft.region.t);
      video.scrollIntoView({ block: 'nearest' });
      $('draw').textContent = 'Finish drawing';
    } else $('draw').textContent = 'Draw area';
    paint();
  }
  function point(e) {
    const r = el.getBoundingClientRect();
    return [clamp((e.clientX - r.left) / r.width, 0, 1), clamp((e.clientY - r.top) / r.height, 0, 1)];
  }
  el.onpointerdown = (e) => {
    if (!drawing || !ctx.draft) return;
    ctx.player.pause();
    el.setPointerCapture(e.pointerId);
    const [x, y] = point(e);
    drag = {
      x,
      y,
      initial: ctx.draft.region?.box,
      mode: e.target === el ? 'new' : e.target.dataset.grip || 'move',
    };
  };
  el.onpointermove = (e) => {
    if (!drag || !ctx.draft) return;
    const [x, y] = point(e),
      { mode, initial } = drag;
    let [a, b, w, h] = initial || [drag.x, drag.y, 0, 0];
    if (mode === 'move') {
      a = clamp(a + x - drag.x, 0, 1 - w);
      b = clamp(b + y - drag.y, 0, 1 - h);
    } else {
      const u = mode === 'new' ? drag.x : a + (mode.includes('w') ? w : 0);
      const v = mode === 'new' ? drag.y : b + (mode.includes('n') ? h : 0);
      a = Math.min(x, u);
      b = Math.min(y, v);
      w = Math.abs(u - x);
      h = Math.abs(v - y);
    }
    if (w < 0.002 || h < 0.002) return;
    ctx.draft.region = { t: ctx.player.pos.src, box: [a, b, w, h] };
    paint();
    ctx.persist();
  };
  el.onlostpointercapture = () => (drag = null);
  return { clear, paint, draw, show };
}
