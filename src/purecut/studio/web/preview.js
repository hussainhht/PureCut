import { $, api, dialog, esc, error, toast, pct } from './ui.js';

export function previews(ctx) {
  const { available, player, names, media } = ctx;
  const place = (m) => `/api/jobs/${m.job}/preview`;
  const sides = Object.keys(names).filter((s) => available[s]);
  const active = new Set(),
    requested = new Set();
  let status = {},
    timeout,
    offered = false;
  function load(which, preview) {
    const v = $(which),
      resume = player.playing;
    if (preview) active.add(which);
    else active.delete(which);
    if (resume) player.pause();
    const target = player.at(v);
    v.addEventListener(
      'loadedmetadata',
      () => {
        if (!v.seeking && target && Math.abs(v.currentTime - target) > 0.001) v.currentTime = target;
        player.paint();
        if (resume) player.play();
      },
      { once: true },
    );
    const m = media[which];
    v.src = `/media/${m.job}/${m.which}?render=${m.render || ''}${preview ? '&preview=1' : ''}`;
  }
  function open() {
    dialog(
      'Preview copies',
      `<p>Use a smaller local copy for smoother scrubbing. Your files stay unchanged.</p>
      <div id="previewStatus"></div>`,
    );
    render();
  }
  function render() {
    const target = $('previewStatus');
    if (!target) return;
    target.innerHTML = sides
      .map((which) => {
        const p = status[which] || {};
        const working = p.state === 'working';
        const action = active.has(which)
          ? 'Use full file'
          : p.state === 'ready'
            ? 'Use preview copy'
            : 'Make a preview copy';
        return `<article><h3>${names[which]}</h3>
        <p>${esc($(which).error ? 'This browser could not play the file.' : p.why)}</p>
        ${
          working
            ? `<progress max="1" value="${p.progress}"></progress> ${pct(p.progress)}`
            : `<button data-which="${which}" class="outline">${action}</button>`
        }</article>`;
      })
      .join('');
    for (const b of target.querySelectorAll('button'))
      b.onclick = async () => {
        const which = b.dataset.which;
        if (status[which]?.state === 'ready') {
          load(which, !active.has(which));
          render();
          return;
        }
        b.disabled = true;
        try {
          const m = media[which];
          await api(place(m), 'POST', { which: m.which, render: m.render });
          requested.add(which);
          poll();
        } catch (err) {
          error(err);
          b.disabled = false;
        }
      };
  }
  async function poll() {
    clearTimeout(timeout);
    try {
      const found = await Promise.all(sides.map((s) => api(place(media[s]) + '?render=' + (media[s].render || ''))));
      status = Object.fromEntries(sides.map((s, i) => [s, found[i][media[s].which]]));
      let working = false;
      for (const which of sides) {
        const p = status[which];
        if (p.state === 'working') {
          working = true;
          requested.add(which);
        }
        if (p.state === 'ready' && (requested.delete(which) || (!offered && p.needed))) {
          load(which, true);
          toast(names[which] + ' preview ready');
        } else if (p.needed && !offered && p.state !== 'ready') open();
      }
      offered = true;
      render();
      if (working) timeout = setTimeout(poll, 750);
    } catch (err) {
      error(err);
    }
  }
  $('preview').onclick = open;
  $('preview').disabled = !sides.length;
  for (const which of sides) {
    $(which).onerror = () => {
      player.paint();
      open();
    };
    load(which, false);
  }
  poll();
}
