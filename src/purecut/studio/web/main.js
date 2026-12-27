import { $, api, error, storage, toast, setupIcons } from './ui.js';
import { timeMap, sameClock } from './timemap.js';
import { players } from './players.js';
import { timeline } from './timeline.js';
import { inspector } from './inspector.js';
import { feedback } from './feedback.js';
import { areas } from './areas.js';
import { previews } from './preview.js';
import { keys } from './keys.js';

const ctx = {};
const params = new URLSearchParams(location.search);
setupIcons();
keys(ctx);

async function change(id, render, feedback, against) {
  ctx.flush?.();
  await ctx.feedback?.settled();
  const next = new URLSearchParams({ job: id });
  if (render) next.set('render', render);
  if (feedback) next.set('feedback', feedback);
  if (against) next.set('against', against);
  location.search = next;
}
function select(item, card = false) {
  if (!item) return;
  ctx.player.pause();
  ctx.player.setLoop(false);
  ctx.selection = item;
  if (card) ctx.player.switchTo('output');
  else if (ctx.map.fromSource(item.src[0]).cut && ctx.player.view !== 'source') {
    if (ctx.player.view === 'both') ctx.player.switchTo('both', 'source');
    else ctx.player.switchTo('source');
  } else if (ctx.left.fromSource(item.src[0]).cut && ctx.player.view !== 'output')
    ctx.player.switchTo(ctx.player.view === 'both' ? 'both' : 'output', 'output');
  ctx.player.seek(item.src[0]);
  ctx.inspector.inspect(item);
  ctx.timeline.select(item);
}
function navigate(dir, unreviewed = false) {
  const pool = unreviewed ? ctx.edits : ctx.timeline.filtered;
  const choices = unreviewed ? pool.filter((e) => !ctx.reviewed.has(e.id) && e !== ctx.selection) : pool;
  if (!choices.length) return toast(unreviewed ? 'No more unreviewed edits' : 'No matching edits');
  const i = choices.indexOf(ctx.selection);
  if (i >= 0) select(choices[(i + dir + choices.length) % choices.length]);
  else {
    // Not in the list: go on from its place in the film. Edits that start together keep their order.
    const place = (e) => [e.src[0], ctx.edits.includes(e) && ctx.edits.includes(ctx.selection) ? ctx.edits.indexOf(e) : 0];
    const [t, k] = place(ctx.selection);
    const side = (e) => Math.sign(place(e)[0] - t || (ctx.edits.includes(e) ? place(e)[1] - k : 0));
    select(dir > 0 ? choices.find((e) => side(e) > 0) || choices[0] : choices.findLast((e) => side(e) < 0) || choices.at(-1));
  }
}
async function init() {
  const { jobs, selected } = await api('/api/jobs');
  if (!jobs.length) {
    $('loading').textContent = 'No jobs found. Open Review Studio with a PureCut working folder.';
    return;
  }
  const requested = params.get('job');
  const id = [requested, storage('job'), selected, jobs[0].id].find((id) => jobs.some((j) => j.id === id));
  if (requested && requested !== id) toast('Job unavailable. Opened the last available job.');
  const info = jobs.find((j) => j.id === id);
  for (const j of jobs) {
    const label = `${j.title}  ·  ${j.updated.slice(0, 10)}  ·  ${j.renders} render${j.renders === 1 ? '' : 's'}`;
    $('job').add(new Option(label, j.id, false, j.id === id));
  }
  $('job').disabled = false;
  $('job').onchange = (e) => change(e.target.value);
  const render = params.get('render');
  const base = '/api/jobs/' + encodeURIComponent(id);
  const query = render ? '?render=' + encodeURIComponent(render) : '';
  const [job, { items }, { copies }] = await Promise.all([
    api(base + query),
    api(base + '/feedback'),
    api(base + '/copies' + query),
  ]);
  const earlier = await earlierCopy(base, job, copies, id, render);
  storage('job', id);
  history.replaceState(
    null,
    '',
    '?job=' + id + (render && job.render ? '&render=' + job.render : '') + (earlier ? '&against=' + earlier.key : ''),
  );
  document.title = job.title + ' · PureCut Review Studio';
  for (const v of job.renders) $('render').add(new Option(v.id, v.id, false, v.id === job.render));
  $('render').hidden = job.renders.length < 2;
  $('render').onchange = (e) => change(id, e.target.value);
  const available = {
    source: !!earlier || info.source_exists,
    output: !!job.output && (job.renders.find((v) => v.id === job.render)?.exists ?? info.output_exists),
  };
  const candidates = job.candidates.map((c) => ({
    ...c,
    category: c.label,
    confidence: c.score,
    track: 'uncertain',
    tracks: ['uncertain'],
    action: 'No edit applied',
    status: 'candidate',
    requires_review: true,
  }));
  const edits = [...job.edits, ...candidates].sort((a, b) => a.src[0] - b.src[0]);
  for (const edit of edits) if (edit.card) edit.tracks.push('cards');
  const changes = (earlier?.changes || []).map((c) => ({
    ...c,
    track: 'changes',
    tracks: ['changes'],
    category: c.part === 'sound' ? 'Sound changed' : 'Picture changed',
    action: c.before + ' → ' + c.now,
    status: c.stricter ? 'stricter' : 'lighter',
  }));
  Object.assign(ctx, {
    job,
    base,
    items,
    available,
    edits,
    changes,
    earlier,
    left: earlier ? timeMap({ ...earlier, source: job.source }) : sameClock,
    names: !earlier
      ? { source: 'Original', output: 'Filtered' }
      : earlier.created <= (job.renders.find((v) => v.id === job.render)?.created ?? '')
        ? { source: 'Earlier', output: 'New' }
        : { source: 'Later', output: 'This copy' },
    lengths: { source: earlier ? earlier.duration : job.source.duration, output: job.output?.duration },
    media: {
      source: earlier ? { job: earlier.job, which: 'output', render: earlier.render } : { job: id, which: 'source', render: job.render },
      output: { job: id, which: 'output', render: job.render },
    },
    select,
    navigate,
    map: timeMap(job),
    selection: changes[0] || edits[0],
    query: job.render ? '?render=' + job.render : '',
    changeRender: (v, f) => change(id, v, f),
  });
  $('loading').hidden = true;
  document.querySelector('main').hidden = false;
  $('report').disabled = false;
  $('loop').disabled = $('around').disabled = $('prev').disabled = $('next').disabled = !edits.length && !changes.length;
  label(ctx);
  if (!available.output || !available.source) {
    const text = !available.source
      ? 'Original file missing'
      : !job.output
        ? 'No copy rendered yet'
        : 'Filtered file missing';
    $('preview').insertAdjacentText('beforebegin', text);
    $('play').disabled = !available.source && !available.output;
    if ($('play').disabled) {
      $('original').hidden = $('filtered').hidden = true;
      $('pictures').append('Video files missing');
    }
  }
  ctx.feedback = feedback(ctx);
  ctx.player = players(ctx);
  ctx.areas = areas(ctx);
  ctx.timeline = timeline(ctx);
  ctx.frame = ({ src }, playing) => {
    ctx.timeline.frame(src, playing);
    ctx.areas.paint(src);
  };
  ctx.inspector = inspector(ctx);
  $('next').onclick = () => navigate(1);
  $('prev').onclick = () => navigate(-1);
  previews(ctx);
  if (earlier && available.output) ctx.player.switchTo('both');
  const item = items.find((i) => i.id === params.get('feedback'));
  if (item && item.render === job.render) ctx.jump(item, true);
  else if (ctx.selection && !ctx.draft) ctx.player.seek(ctx.selection.src[0]);
}
// Another finished copy of the same film can take the place of the original in the left picture.
async function earlierCopy(base, job, copies, id, render) {
  const box = $('against');
  const key = (c) => c.job + '.' + c.render;
  const wanted = params.get('against');
  const chosen = copies.find((c) => key(c) === wanted);
  if (wanted && !chosen) toast('The earlier copy is not available any more.');
  box.add(new Option('Compare with the original', ''));
  for (const c of copies)
    box.add(new Option(`Compare with ${c.name} · ${c.created.slice(0, 10)} · ${c.render}`, key(c), false, c === chosen));
  box.hidden = !copies.length;
  box.onchange = () => change(id, render, null, box.value);
  if (!chosen) return null;
  const ask = new URLSearchParams({ render: job.render, with: chosen.job, version: chosen.render });
  return { ...(await api(base + '/compare?' + ask)), key: key(chosen) };
}
function label({ names, earlier }) {
  for (const [which, name] of Object.entries(names)) {
    const button = document.querySelector(`#views [data-view=${which}]`);
    button.textContent = name;
    button.title = `${name} (${which === 'source' ? 'A' : 'B'})`;
    $(which).ariaLabel = name;
    $(which === 'source' ? 'srcName' : 'outName').textContent = name;
  }
  const changed = document.querySelector('#state [value=changed]');
  changed.hidden = changed.disabled = !earlier;
  if (earlier) $('state').value = 'changed';
}
init().catch((err) => {
  $('loading').hidden = false;
  $('loading').textContent = 'Unable to open this job. ' + err.message;
  document.querySelector('main').hidden = true;
  error(err);
});
