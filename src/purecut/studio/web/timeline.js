import { $, all, esc, icon, pct, pressed, storage, title } from './ui.js';
import { time, clamp } from './timemap.js';
import { painter, tracks } from './tracks.js';

export function timeline(ctx) {
  const chart = $('chart'),
    tip = $('tip'),
    duration = ctx.job.source.duration;
  const state = {
    left: 0,
    span: duration,
    mini: 22,
    ruler: 23,
    muted: new Set(),
    hidden: new Set(),
    filtered: [],
    byTrack: {},
    rows: [],
    follow: true,
  };
  const { draw, head, x, waveform, hits } = painter(ctx, state);
  let page = 0,
    sort = 'time',
    drag,
    pinch,
    lastSeek = 0;
  const pointers = new Map();
  const shown = Object.keys(tracks).filter((id) => id !== 'changes' || ctx.earlier);
  const tAt = (a) => clamp(state.left + (a * state.span) / state.w, 0, duration);

  function layout() {
    if ($('tracks').hidden) return;
    state.w = chart.clientWidth;
    state.h = chart.clientHeight;
    state.row = (state.h - state.ruler - state.mini) / Math.max(1, state.rows.length);
    draw();
  }
  function scroll(t, follow = false) {
    state.left = clamp(t, 0, duration - state.span);
    state.follow = follow;
    draw();
  }
  function reveal(t) {
    state.follow = true;
    if (x(t) < 0 || x(t) > state.w) scroll(t - state.span / 3, true);
  }
  function zoom(factor, anchor = ctx.player.pos.src) {
    const old = state.span;
    state.span = clamp(old * factor, Math.min(1, duration), duration);
    const fraction = (anchor - state.left) / old;
    scroll(anchor - state.span * (fraction < 0 || fraction > 1 ? 0.5 : fraction), true);
  }
  function filter() {
    const mode = $('state').value;
    state.cursor = null;
    const pool = mode === 'changed' ? ctx.changes : ctx.edits;
    state.filtered = pool.filter(
      (item) =>
        item.tracks.some((id) => !state.hidden.has(id)) &&
        (mode === 'all' ||
          mode === 'changed' ||
          (mode === 'needs' ? item.requires_review || item.track === 'uncertain' : !ctx.reviewed.has(item.id))),
    );
    state.rows = shown.filter((id) => !state.hidden.has(id));
    // While the changes are browsed, the edits stay in view: they explain them.
    const drawn = mode === 'changed' ? ctx.edits : state.filtered;
    state.byTrack = Object.fromEntries(
      state.rows.map((id) => [id, id === 'changes' ? ctx.changes : drawn.filter((item) => item.tracks.includes(id))]),
    );
    $('names').innerHTML =
      '<span class="label">Original</span>' +
      state.rows
        .map((id) => {
          const [name, dark, light] = tracks[id],
            on = !state.muted.has(id);
          return `<button data-track="${id}" aria-pressed="${on}" title="${on ? 'Hide' : 'Show'} ${name}"><i style="--dark:${dark};--light:${light}"></i>${name}${icon(on ? 'eye' : 'off')}</button>`;
        })
        .join('') +
      '<span class="label">Overview</span>';
    all('#names button').forEach(
      (b) =>
        (b.onclick = () => {
          const id = b.dataset.track;
          if (!state.muted.delete(id)) state.muted.add(id);
          pressed(b, !state.muted.has(id));
          b.querySelector('svg').outerHTML = icon(state.muted.has(id) ? 'off' : 'eye');
          b.title = (state.muted.has(id) ? 'Show ' : 'Hide ') + tracks[id][0];
          draw();
        }),
    );
    all('#chips button').forEach((b) => pressed(b, !state.hidden.has(b.dataset.id)));
    $('categories').textContent = state.hidden.size ? 'Tracks · ' + state.rows.length : 'Tracks';
    $('categories').insertAdjacentHTML('afterbegin', icon('filter'));
    layout();
    list();
  }
  function list() {
    if ($('editList').hidden) return;
    const items = state.filtered.slice();
    if (sort === 'confidence') items.sort((a, b) => (a.confidence ?? 0) - (b.confidence ?? 0));
    const pages = Math.max(1, Math.ceil(items.length / 40));
    page = Math.min(page, pages - 1);
    const slice = items.slice(page * 40, page * 40 + 40);
    $('editList').innerHTML =
      `<div class="bar">
      <button id="sort">Sort by ${sort === 'time' ? 'confidence' : 'time'}</button>
      <span>${items.length} results</span><button id="back" ${!page ? 'disabled' : ''}>Previous</button>
      ${page + 1} / ${pages}<button id="more" ${page + 1 === pages ? 'disabled' : ''}>Next</button></div>` +
      slice
        .map(
          (item) => `<button class="entry" aria-pressed="${item === ctx.selection}">
        <span class="mono">${esc(item.id)}</span><span class="mono">${time(item.src[0])}</span>
        <span>${esc(title(item.category))} · ${esc(item.action)}</span><span>${item.part ? item.seconds + ' s' : pct(item.confidence)}</span></button>`,
        )
        .join('');
    all('.entry').forEach((b, i) => (b.onclick = () => ctx.select(slice[i])));
    $('sort').onclick = () => {
      sort = sort === 'time' ? 'confidence' : 'time';
      page = 0;
      list();
    };
    $('sort').title = 'Currently sorted by ' + sort;
    $('back').onclick = () => {
      page--;
      list();
    };
    $('more').onclick = () => {
      page++;
      list();
    };
  }
  function toggleList(show) {
    $('tracks').hidden = $('zoom').hidden = show;
    $('editList').hidden = !show;
    pressed($('graph'), !show);
    pressed($('list'), show);
    layout();
    list();
  }
  $('list').onclick = () => toggleList(true);
  $('graph').onclick = () => toggleList(false);
  $('state').onchange = () => {
    page = 0;
    filter();
    $('state').blur();
  };
  $('chips').innerHTML = shown
    .map((id) => `<button data-id="${id}">${tracks[id][0]}</button>`)
    .join('');
  all('#chips button').forEach(
    (b) =>
      (b.onclick = () => {
        const id = b.dataset.id;
        if (!state.hidden.delete(id)) state.hidden.add(id);
        filter();
      }),
  );
  $('all').onclick = () => {
    state.hidden.clear();
    state.muted.clear();
    filter();
  };
  $('categories').onclick = () => {
    const rect = $('categories').getBoundingClientRect();
    $('filters').style.left = Math.max(4, Math.min(innerWidth - 286, rect.left)) + 'px';
    $('filters').style.top = Math.max(4, rect.top - 248) + 'px';
  };
  $('plus').onclick = () => zoom(0.6);
  $('minus').onclick = () => zoom(1 / 0.6);
  $('fit').onclick = () => zoom(Infinity);
  chart.onwheel = (e) => {
    e.preventDefault();
    tip.hidden = true;
    const delta = e.deltaY || e.deltaX;
    if (e.ctrlKey || e.metaKey) zoom(Math.exp(clamp(delta * 0.008, -1, 1)), tAt(e.offsetX));
    else scroll(state.left + ((e.deltaX || delta) * state.span) / state.w);
  };
  function hit(a, b) {
    return hits().findLast((r) => a >= r.a - 3 && a <= r.b + 3 && b >= r.y - 3 && b < r.y + r.h + 3);
  }
  function hover(e, a, b) {
    if (b >= state.h - state.mini) {
      tip.hidden = true;
      chart.style.cursor = 'grab';
      return;
    }
    const r = hit(a, b),
      item = r?.item;
    chart.style.cursor = handle(a, b) >= 0 ? 'ew-resize' : item ? 'pointer' : 'crosshair';
    const t = tAt(a),
      { out, cut } = ctx.map.fromSource(t);
    const lines = [`Original ${time(t)} · ${cut ? 'Removed' : time(out) + ' filtered'}`];
    if (item) {
      lines.unshift(
        `${item.id || 'Draft'} · ${title(item.category)} · ${item.status || item.state || ''}`,
        item.src.map(time).join(' – '),
        (item.action || title(item.verdict)) + (item.confidence != null ? ' · ' + pct(item.confidence) : ''),
      );
    }
    tip.textContent = lines.join('\n');
    tip.hidden = false;
    tip.style.left = Math.max(4, Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 4)) + 'px';
    tip.style.top = Math.max(4, e.clientY - tip.offsetHeight - 12) + 'px';
  }
  function handle(a, b) {
    if (
      !ctx.draft ||
      state.muted.has('feedback') ||
      state.rows[Math.floor((b - state.ruler) / state.row)] !== 'feedback'
    )
      return -1;
    const [l, r] = ctx.draft.src.map(x);
    return Math.min(Math.abs(l - a), Math.abs(r - a)) <= 8 ? (a < (l + r) / 2 ? 0 : 1) : -1;
  }
  function scrub(a, final = false) {
    if (final || performance.now() - lastSeek > 48) {
      lastSeek = performance.now();
      ctx.player.seek(tAt(a));
    }
  }
  chart.onpointerdown = (e) => {
    if (e.button !== 0) return;
    tip.hidden = true;
    chart.setPointerCapture(e.pointerId);
    const a = e.offsetX,
      b = e.offsetY;
    pointers.set(e.pointerId, a);
    if (pointers.size === 2) {
      const [u, v] = pointers.values();
      pinch = Math.abs(u - v);
      drag = null;
      return;
    }
    if (b >= state.h - state.mini) {
      const t = (a * duration) / state.w;
      drag = {
        type: 'mini',
        offset: t >= state.left && t <= state.left + state.span ? t - state.left : state.span / 2,
      };
      scroll(t - drag.offset);
      return;
    }
    const which = handle(a, b);
    if (which >= 0) {
      drag = { type: 'handle', which };
      return;
    }
    const r = hit(a, b);
    if (r && b >= state.ruler) {
      drag = { type: 'region', r, a };
      return;
    }
    drag = { type: 'scrub', resume: ctx.player.playing };
    ctx.player.pause();
    scrub(a, true);
  };
  chart.onpointermove = (e) => {
    const a = e.offsetX;
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, a);
    if (pointers.size === 2) {
      const [u, v] = pointers.values(),
        now = Math.abs(u - v);
      if (pinch && now > 3) zoom(pinch / now, tAt((u + v) / 2));
      pinch = now;
    } else if (!drag) hover(e, a, e.offsetY);
    else if (drag.type === 'mini') scroll((a * duration) / state.w - drag.offset);
    else if (drag.type === 'handle') ctx.mark(drag.which, tAt(a));
    else {
      if (drag.type === 'region' && Math.abs(drag.a - a) > 4) {
        drag = { type: 'scrub', resume: ctx.player.playing };
        ctx.player.pause();
      }
      if (drag.type === 'scrub') scrub(a);
    }
  };
  chart.onpointerup = (e) => {
    pointers.delete(e.pointerId);
    if (drag?.type === 'scrub') {
      scrub(e.offsetX, true);
      if (drag.resume) ctx.player.play();
    } else if (drag?.type === 'region') {
      const { item, row } = drag.r;
      if (row === 'feedback') ctx.jump(item);
      else ctx.select(item, row === 'cards');
    }
    drag = null;
  };
  chart.onpointercancel = () => {
    drag = null;
    pointers.clear();
  };
  chart.onpointerleave = () => (tip.hidden = true);
  chart.onkeydown = (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || !state.filtered.length) return;
    if (e.key === 'Enter') ctx.select(state.cursor || ctx.selection || state.filtered[0]);
    else if (e.key.startsWith('Arrow')) {
      const dir = ['ArrowUp', 'ArrowLeft'].includes(e.key) ? -1 : 1;
      const i = state.filtered.indexOf(state.cursor || ctx.selection);
      state.cursor = state.filtered[clamp(i + dir, 0, state.filtered.length - 1)];
      reveal(state.cursor.src[0]);
      draw();
      $('live').textContent = state.cursor.id + ' ' + state.cursor.category + ' ' + time(state.cursor.src[0]);
    } else return;
    e.preventDefault();
  };

  const resize = $('resize');
  function height(n) {
    const size = clamp(n, 310, Math.max(310, innerHeight - 305));
    document.documentElement.style.setProperty('--timeline', size + 'px');
    storage('height', size);
  }
  if (storage('height')) height(storage('height'));
  resize.onpointerdown = (e) => {
    const start = e.clientY,
      initial = $('timeline').clientHeight;
    resize.setPointerCapture(e.pointerId);
    resize.onpointermove = (e) => height(initial + start - e.clientY);
    resize.onlostpointercapture = () => (resize.onpointermove = null);
  };
  resize.onkeydown = (e) => {
    if (['ArrowUp', 'ArrowDown'].includes(e.key)) {
      height($('timeline').clientHeight + (e.key === 'ArrowUp' ? 12 : -12));
      e.preventDefault();
    }
  };
  new ResizeObserver(layout).observe(chart);
  document.fonts.ready.then(draw);
  document.addEventListener('themechange', draw);
  ctx.reveal = reveal;
  ctx.audio = (which) => {
    waveform(which);
    draw();
  };
  ctx.audio(ctx.player.sound);
  filter();
  return {
    filter,
    draw,
    get filtered() {
      return state.filtered;
    },
    frame(t, playing) {
      if (playing && state.follow && (x(t) > state.w || x(t) < 0)) reveal(t);
      else head();
    },
    select(item) {
      state.cursor = null;
      $('live').textContent = item.id + ' ' + title(item.category) + ' ' + time(item.src[0]);
      draw();
      list();
    },
  };
}
