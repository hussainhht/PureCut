import { $, all, icon, pressed, toast, api, error } from './ui.js';
import { clamp, parseTime, time } from './timemap.js';

export function players(ctx) {
  const { job, map, left, available, names } = ctx;
  const videos = [$('source'), $('output')];
  const buttons = all('#views [data-view]');
  let view = available.source ? 'source' : 'output',
    sound = view;
  let starting = false,
    playing = false,
    muted = false,
    rate = 1,
    loop = false,
    stopAt = null;
  // Every position carries both clocks and the one of the left picture, which may be an earlier copy.
  const both = (p, l = left.fromSource(p.src)) => ({ ...p, left: l });
  const fromSource = (t) => both(map.fromSource(t));
  const fromOutput = (t) => both(map.fromOutput(t));
  function fromLeft(t) {
    const l = left.fromOutput(t);
    return both(map.fromSource(l.src), l);
  }
  let pos = fromSource(0),
    raf,
    interval,
    lastFrame,
    anchor;
  const pending = new Map();
  const master = () => $(view === 'both' ? sound : view);
  const convert = (t) => (master() === $('source') ? fromLeft(t) : fromOutput(t));
  const at = (v) => (v === $('source') ? pos.left.out : pos.out);

  // Coalesce scrub requests. Assigning currentTime repeatedly while seeking can
  // keep a decoder from ever presenting the requested picture.
  function place(video, t) {
    if (video.seeking || !video.readyState) {
      pending.set(video, t);
      return;
    }
    pending.delete(video);
    if (Math.abs(video.currentTime - t) > 0.001) video.currentTime = t;
  }
  function start(v) {
    if (v.paused && !v.error && v.src && !v.ended)
      v.play().catch((err) => {
        if (err.name !== 'AbortError' && v === master() && playing) {
          pause();
          error(err);
        }
      });
  }
  function sync(force = false) {
    const lead = master();
    for (const v of videos) {
      if (!available[v.id]) continue;
      const target = at(v);
      // The other picture waits while this one shows what it does not have.
      const hold = v !== lead && (v === $('output') ? pos.cut || pos.left.card : pos.card || pos.left.cut);
      const drift = target - v.currentTime;
      const lock = force || hold || !playing;
      if (!playing || hold) v.pause();
      if (lock || (v !== lead && Math.abs(drift) > 0.25 && !v.seeking)) place(v, target);
      // Once correcting, settle close to zero instead of hovering at the limit.
      const threshold = v.playbackRate === rate ? 0.035 : 0.015;
      const adjust = v !== lead && !lock && Math.abs(drift) > threshold && Math.abs(drift) <= 0.25;
      const speed = rate * (adjust ? 1 + Math.sign(drift) * 0.06 : 1);
      if (v.playbackRate !== speed) v.playbackRate = speed;
      if (playing && !hold) start(v);
    }
    paint();
  }
  function paint() {
    const src = time(pos.src),
      out = time(pos.out);
    if (document.activeElement !== $('time')) $('time').value = src;
    $('srcClock').textContent = src;
    $('outClock').textContent = out;
    if (view === 'output') $('copyTime').textContent = names.output + ' ' + out;
    for (const v of videos) {
      const label = v.parentElement.querySelector('.hold');
      let text = '';
      if (v.error) text = 'Cannot play this file. Open Previews to make a copy.';
      else if (v === $('source') && pos.card) text = 'Story card in the copy';
      else if (v === $('source') && pos.left.cut) text = `Removed from the ${names.source.toLowerCase()} copy`;
      else if (v === $('output') && pos.left.card) text = `Story card in the ${names.source.toLowerCase()} copy`;
      else if (v === $('output') && pos.cut) {
        const { src, edits } = pos.cut;
        text = 'Removed from the copy\n' + +(src[1] - src[0]).toFixed(3) + ' s · ' + edits.join(', ');
      }
      if (label.textContent !== text) label.textContent = text;
      label.hidden = !text;
    }
    ctx.frame?.(pos, playing);
  }
  function tick() {
    if (!playing) return;
    const v = master();
    if (!pending.has(v) && !v.seeking) {
      pos = convert(v.currentTime);
      if (loop && ctx.selection && (pos.src >= ctx.selection.src[1] || v.ended)) {
        seek(ctx.selection.src[0]);
      } else if (v.ended || (pos.src >= stopAt && stopAt !== null)) {
        pause();
      } else sync();
    }
  }
  function fallback() {
    if (!playing) return;
    // Also catch splices between decoded video frames, and audio-only advances.
    tick();
    if (playing) raf = requestAnimationFrame(fallback);
  }
  for (const v of videos) {
    function frame(now, metadata) {
      if (v === master()) {
        const delta = metadata.mediaTime - lastFrame;
        if (delta > 0.005 && delta < 0.1 && playing) interval = delta;
        lastFrame = metadata.mediaTime;
        tick();
      }
      v.requestVideoFrameCallback(frame);
    }
    v.requestVideoFrameCallback?.(frame);
    function flush() {
      if (pending.has(v)) place(v, pending.get(v));
      if (playing && !v.seeking) tick();
    }
    v.onloadedmetadata = flush;
    v.onseeked = flush;
    v.onended = tick;
  }
  function seek(t, output = false) {
    const target = output ? fromOutput(t) : fromSource(t);
    // A splice is many-to-one. Preserve a paused source seek when comparing
    // the two views, even if the copy has no matching frame there.
    anchor = !playing && (target.cut || target.left.cut) ? target : null;
    pos = convert(atClock(target));
    sync(true);
    ctx.reveal?.(pos.src);
  }
  function atClock(target) {
    return master() === $('source') ? target.left.out : target.out;
  }
  function play() {
    if (playing || !available[master().id]) return;
    if (master().ended || atClock(pos) >= ctx.lengths[master().id]) seek(0);
    // Starting while one decoder is still seeking lets the other run ahead.
    // The seeked handlers release both together once their targets have landed.
    const waiting = videos.filter((v) => available[v.id] && !v.error && v.seeking);
    if (waiting.length) {
      starting = true;
      waiting[0].addEventListener(
        'seeked',
        () => {
          if (starting) play();
        },
        { once: true },
      );
      return;
    }
    starting = false;
    anchor = null;
    playing = true;
    $('play').innerHTML = icon('pause');
    $('play').ariaLabel = $('play').title = 'Pause (Space)';
    sync();
    raf = requestAnimationFrame(fallback);
  }
  function pause() {
    starting = false;
    playing = false;
    stopAt = null;
    cancelAnimationFrame(raf);
    $('play').innerHTML = icon('play');
    $('play').ariaLabel = $('play').title = 'Play (Space)';
    sync();
  }
  function audio() {
    for (const v of videos) v.muted = true;
    $(sound).muted = muted;
    $('sound').dataset.which = sound;
    $('sound').ariaLabel = names[sound] + ' sound. Switch sound (S)';
    $('sound').innerHTML = icon('sound') + names[sound];
    $('mute').innerHTML = icon(muted ? 'mute' : 'sound');
    $('mute').ariaLabel = $('mute').title = muted ? 'Unmute (M)' : 'Mute (M)';
    pressed($('mute'), muted);
    ctx.audio?.(sound);
  }
  function switchTo(nextView, nextSound = sound) {
    if (buttons.find((b) => b.dataset.view === nextView).disabled) return;
    const old = master();
    view = nextView;
    sound = nextSound;
    $('stage').dataset.view = view;
    buttons.forEach((b) => pressed(b, b.dataset.view === view));
    if (old !== master()) {
      if (!playing && !anchor && (pos.card || pos.cut)) anchor = pos;
      pos = convert(atClock(anchor || pos));
      if (loop && ctx.selection && master() === $('output')) {
        const [a, b] = ctx.selection.src;
        if (map.fromSource(a).out === map.fromSource(b).out) setLoop(false);
      }
    }
    audio();
    sync(true);
  }
  function setLoop(value) {
    loop = value;
    pressed($('loop'), value);
  }
  function boundaries() {
    const [a, b] = ctx.selection.src;
    if (master() === $('output') && map.fromSource(a).out === map.fromSource(b).out) switchTo('source');
    return [a, b];
  }
  $('loop').onclick = () => {
    if (!ctx.selection) return;
    setLoop(!loop);
    if (loop) {
      seek(boundaries()[0]);
      play();
    }
  };
  $('around').onclick = () => {
    if (!ctx.selection) return;
    setLoop(false);
    const [a, b] = boundaries();
    seek(a - 3);
    stopAt = b + 3;
    play();
  };
  buttons.forEach((b) => {
    const mode = b.dataset.view;
    b.disabled = mode === 'both' ? !available.source || !available.output : !available[mode];
    b.onclick = () => switchTo(mode);
  });
  $('play').onclick = () => (playing || starting ? pause() : play());
  $('sound').disabled = !available.source || !available.output;
  $('sound').onclick = () => switchTo(view, sound === 'source' ? 'output' : 'source');
  $('mute').onclick = () => {
    muted = !muted;
    audio();
  };
  $('volume').oninput = (e) => {
    for (const v of videos) v.volume = +e.target.value;
    muted = !+e.target.value;
    audio();
  };
  for (const n of [0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 4])
    $('rate').add(new Option(n + '×', n, false, n === 1));
  $('rate').onchange = (e) => {
    rate = +e.target.value;
    sync();
    e.target.blur();
  };
  $('full').disabled = !document.fullscreenEnabled;
  $('full').onclick = () =>
    (document.fullscreenElement ? document.exitFullscreen() : $('stage').requestFullscreen()).catch(error);
  document.onfullscreenchange = () => pressed($('full'), document.fullscreenElement);
  $('duration').textContent = '/ ' + time(job.source.duration);
  $('time').onfocus = (e) => e.target.select();
  $('time').onchange = (e) => {
    const t = parseTime(e.target.value);
    if (Number.isFinite(t)) seek(t);
    else toast('Enter seconds or H:MM:SS.mmm');
    e.target.value = time(pos.src);
  };
  $('time').onkeydown = (e) => {
    if (e.key === 'Escape') e.target.value = time(pos.src);
    if (['Enter', 'Escape'].includes(e.key)) e.target.blur();
  };

  let times = [],
    steps = Promise.resolve();
  async function stepFrame(dir) {
    pause();
    const filtered = master() === $('output');
    if (!times.length || pos.src <= times[1] || pos.src >= times.at(-2)) {
      try {
        times = (await api(ctx.base + '/frames?t=' + pos.src + '&count=120')).times;
      } catch {
        return seek(pos.src + dir * (interval || 0.04));
      }
    }
    const i = times.findLastIndex((t) => t <= pos.src + 0.00001);
    const step = interval || times[i + 1] - times[i] || times[i] - times[i - 1] || 0.04;
    if (filtered && pos.card) return seek(pos.out + dir * step, true);
    const target = times[i + dir] ?? (dir < 0 ? 0 : job.source.duration);
    const cut = filtered && map.fromSource(target).cut;
    if (cut && dir < 0) {
      if (cut.card) return seek(pos.out - step, true);
      // A cut may be much longer than this window of source frame times.
      if (cut.src[0] <= times[0] && times[0] > 0)
        times = (await api(ctx.base + '/frames?t=' + cut.src[0] + '&count=120')).times;
      return seek(times.findLast((t) => t < cut.src[0]) ?? 0);
    }
    seek(target);
  }
  switchTo(view);
  return {
    seek,
    pause,
    play,
    switchTo,
    setLoop,
    paint,
    at,
    step: (dir) => {
      steps = steps.then(() => stepFrame(dir)).catch(error);
    },
    skip: (seconds) => (master() === $('output') ? seek(pos.out + seconds, true) : seek(pos.src + seconds)),
    get pos() {
      return pos;
    },
    get playing() {
      return playing;
    },
    get view() {
      return view;
    },
    get sound() {
      return sound;
    },
  };
}
