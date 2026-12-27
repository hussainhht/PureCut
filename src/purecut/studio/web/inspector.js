import { $, all, esc, pct, pressed, storage, title, toast } from './ui.js';
import { categories, verdicts, fields, bindFields, copy } from './feedback.js';
import { parseTime, time, clamp } from './timemap.js';

const range = (pair) => pair.map(time).join(' – ');
function fact(name, value, full = false) {
  return `<div ${full ? 'class="wide"' : ''}><dt class="label">${name}</dt><dd>${esc(value)}</dd></div>`;
}
export function inspector(ctx) {
  const key = 'draft-' + ctx.job.id + '-' + ctx.job.render;
  const panel = $('panel');
  let flush = () => {},
    editMode = false;
  function tab(items) {
    flush();
    panel.hidden = items;
    $('items').hidden = !items;
    pressed($('feedback'), items);
    pressed($('inspect'), !items);
    if (items) ctx.feedback.list();
  }
  $('feedback').onclick = () => tab(true);
  $('inspect').onclick = () => tab(false);

  // What the earlier copy did here and what this one does. The verdict belongs to the edits, which are one step away.
  function change(item) {
    tab(false);
    editMode = false;
    flush = () => {};
    ctx.areas.clear();
    panel.scrollTop = 0;
    const out = item.out.length ? item.out.map(range).join('\n') : 'Not in this copy';
    const edits = item.edits.map((id) => ctx.edits.find((e) => e.id === id)).filter(Boolean);
    panel.innerHTML = `<section class="section">
      <div class="row label">${esc(item.id)}<span class="push status">${esc(item.status)}</span></div>
      <h2>${esc(item.category)}</h2>
      <dl class="change">${fact(ctx.names.source, item.mix.map((m) => m.what + ' · ' + m.seconds + ' s').join('\n'), true)}
        ${fact(ctx.names.output, item.now, true)}
        ${fact('Original', range(item.src), true)}${fact('In this copy', out, true)}</dl>
    </section>${
      edits.length
        ? `<section class="section"><h3>Edits here</h3>${edits
            .slice(0, 12)
            .map((e) => `<button class="outline" data-edit="${esc(e.id)}">${esc(e.id)} · ${esc(title(e.action))}</button>`)
            .join('')}</section>`
        : '<section class="section"><p>No edit in this copy. If something should be hidden here, use Report missed.</p></section>'
    }`;
    all('[data-edit]').forEach((b, i) => (b.onclick = () => ctx.select(edits[i])));
  }
  function inspect(item) {
    if (item.part) return change(item);
    tab(false);
    editMode = true;
    ctx.areas.clear();
    panel.scrollTop = 0;
    const model = structuredClone(
      ctx.reviewed.get(item.id) || {
        kind: 'edit',
        render: ctx.job.render,
        edit: item.id,
        category: Object.hasOwn(categories, item.category) ? item.category : 'other',
        expected: [],
        note: '',
        src: item.src,
      },
    );
    const category = categories[item.category] || title(item.category);
    const out = ctx.job.output
      ? item.out.length
        ? item.out.map(range).join('\n')
        : 'Not in the copy'
      : 'No copy yet';
    const seconds = +(item.src[1] - item.src[0]).toFixed(3);
    panel.innerHTML = `<section class="section">
      <div class="row label">${esc([item.id, item.rule].filter(Boolean).join(' / '))}
        <span class="push status">${esc(item.status)}</span></div>
      <h2>${esc(category)}</h2>
      <div class="row action">${esc(title(item.action))}${item.has_regions ? '<button class="outline push" id="show" aria-pressed="false">Show area</button>' : ''}</div>
      <dl>${fact('Original', range(item.src), true)}${fact(ctx.earlier ? 'This copy' : 'Filtered', out, true)}
        ${fact('Length', seconds + ' s')}${fact('Confidence', pct(item.confidence))}</dl>
      ${item.detectors?.length ? `<div class="detectors"><span class="label">Detectors</span> ${esc(item.detectors.join(', '))}</div>` : ''}
      <p>${esc(item.why)}</p>
      ${item.card ? `<blockquote>${esc(item.card)}</blockquote>` : ''}
      ${item.open?.length ? `<div class="questions"><span class="label">Needs review</span><p>${item.open.map((s) => esc(title(s))).join('<br>')}</p></div>` : ''}
      ${item.note ? `<p>${esc(item.note)}</p>` : ''}
    </section><section class="section">
      <div class="row"><h3>Verdict</h3><span class="push mono" role="status" id="saved"></span></div>
      <div id="verdicts">${Object.entries(verdicts)
        .map(([value, label], i) => `<button data-verdict="${value}"><kbd>${i + 1}</kbd>${label}</button>`)
        .join('')}</div>
      <button id="advance" hidden>Next unreviewed <kbd>Shift + L</kbd></button>
      ${fields(model)}
      <button id="copyOne" class="outline" title="Copy a complete description for a coding agent" hidden>Copy feedback</button>
    </section>`;
    if ($('show')) {
      $('show').disabled = !ctx.available.source;
      $('show').onclick = () => ctx.areas.show(item);
    }
    const saved = $('saved');
    let timer,
      revision = 0;
    function update() {
      all('[data-verdict]').forEach((b) => pressed(b, b.dataset.verdict === model.verdict));
      $('advance').hidden =
        model.verdict !== 'correct' || !ctx.edits.some((e) => e !== item && !ctx.reviewed.has(e.id));
      $('copyOne').hidden = !model.verdict || model.verdict === 'correct' || !ctx.reviewed.has(item.id);
    }
    function save() {
      clearTimeout(timer);
      timer = null;
      if (!model.verdict) {
        saved.textContent = 'Choose a verdict';
        return;
      }
      const n = ++revision;
      saved.textContent = 'Saving…';
      model.state ??= model.verdict === 'correct' ? 'resolved' : 'open';
      ctx.feedback
        .send(model)
        .then(() => {
          if (n !== revision) return;
          saved.textContent = 'Saved';
          update();
        })
        .catch(() => (saved.textContent = 'Not saved'));
    }
    flush = () => {
      if (timer) save();
    };
    all('[data-verdict]').forEach(
      (b) =>
        (b.onclick = () => {
          model.verdict = b.dataset.verdict;
          model.state = model.verdict === 'correct' ? 'resolved' : 'open';
          update();
          save();
        }),
    );
    $('advance').onclick = () => ctx.navigate(1, true);
    $('copyOne').onclick = async () => {
      flush();
      await ctx.feedback.settled(); // the note that was just typed belongs into the text
      copy(ctx.base + '/feedback/' + ctx.reviewed.get(item.id).id + '/prompt');
    };
    bindFields(model, (typing) => {
      clearTimeout(timer);
      if (typing) timer = setTimeout(save, 300);
      else save();
    });
    $('note').onblur = flush;
    update();
  }

  function persist() {
    storage(key, ctx.draft);
    if ($('regionTime')) {
      $('regionTime').textContent = ctx.draft.region ? 'Area at ' + time(ctx.draft.region.t) : '';
      $('clearArea').hidden = !ctx.draft.region;
    }
    ctx.timeline.draw();
  }
  function finish() {
    ctx.draft = null;
    storage(key, null);
    ctx.areas.clear();
    ctx.timeline.draw();
    if (ctx.selection) inspect(ctx.selection);
    else empty();
  }
  function report(model) {
    tab(false);
    flush = () => {};
    editMode = false;
    ctx.areas.clear();
    ctx.draft = model;
    panel.scrollTop = 0;
    panel.innerHTML = `<section class="section missed">
      <div class="label">${model.id ? 'Edit feedback' : 'Draft'} / Original</div>
      <h2>Missed content</h2>
      <div class="times">${['Start', 'End']
        .map(
          (text, i) => `<div><label class="label" for="mark${i}">${text}</label>
        <input class="mono" id="mark${i}" value="${time(model.src[i])}">
        <button class="outline" id="set${i}">Set ${text.toLowerCase()} <kbd>${i ? 'O' : 'I'}</kbd></button></div>`,
        )
        .join('')}</div>
      <label class="label" for="category">Category</label>
      <select id="category">${Object.entries(categories)
        .map(([id, name]) => `<option value="${id}">${name}</option>`)
        .join('')}</select>
      <div class="row"><button id="draw" class="outline" aria-pressed="false">Draw area</button>
      <button id="clearArea">Clear area</button></div><span id="regionTime" class="mono"></span>
      <p id="drawHelp" hidden>Drag on the original picture. Move the box or drag a corner to resize.</p>
      ${fields(model)}
      <div class="row"><button id="save" class="primary">Save feedback</button>
      <button id="cancel">Discard</button></div></section>`;
    $('category').value = model.category;
    $('category').onchange = () => {
      model.category = $('category').value;
      persist();
    };
    for (const i of [0, 1]) {
      $('set' + i).onclick = () => mark(i);
      const input = $('mark' + i);
      input.onchange = () => {
        const t = parseTime(input.value);
        if (Number.isFinite(t)) mark(i, t);
        else {
          input.value = time(model.src[i]);
          toast('Enter seconds or H:MM:SS.mmm');
        }
      };
      input.onkeydown = (e) => {
        if (e.key === 'Enter') input.blur();
      };
    }
    $('draw').disabled = !ctx.available.source;
    $('draw').onclick = ctx.areas.draw;
    $('clearArea').onclick = () => {
      model.region = null;
      ctx.areas.paint();
      persist();
    };
    bindFields(model, persist);
    $('cancel').onclick = finish;
    $('save').onclick = async (e) => {
      const button = e.currentTarget;
      button.disabled = true;
      try {
        await ctx.feedback.send(model);
        finish();
        tab(true);
        toast('Feedback saved');
      } catch {
        button.disabled = false;
      }
    };
    persist();
    ctx.areas.paint();
  }
  function mark(i, t = ctx.player.pos.src) {
    let model = ctx.draft;
    if (!model) {
      model = {
        kind: 'missed',
        verdict: 'missed',
        render: ctx.job.render,
        category: 'other',
        expected: [],
        src: [t, t],
        region: null,
        note: '',
      };
    }
    model.src[i] = clamp(t, 0, ctx.job.source.duration);
    if (model.src[0] > model.src[1]) model.src[1 - i] = model.src[i];
    if (!$('mark0') || panel.hidden) report(model);
    else {
      for (const j of [0, 1]) $('mark' + j).value = time(model.src[j]);
      persist();
    }
  }
  function empty() {
    editMode = false;
    panel.innerHTML = '<p class="empty">No edits in this job. Use Report missed to mark a range.</p>';
  }
  $('report').onclick = () => {
    if (ctx.draft) report(ctx.draft);
    else mark(0);
    panel.scrollIntoView({ block: 'nearest' });
  };
  ctx.mark = mark;
  ctx.persist = persist;
  ctx.flush = () => flush();
  ctx.refresh = (removed) => {
    const items = panel.hidden;
    if (removed && ctx.draft?.id === removed.id) finish();
    else if (editMode && ctx.selection) inspect(ctx.selection);
    if (items) tab(true);
  };
  ctx.jump = (item, editing = false) => {
    if (editing && item.render && item.render !== ctx.job.render) return ctx.changeRender(item.render, item.id);
    if (!editing && item.id && $('panel').hidden) {
      ctx.player.pause();
      ctx.player.switchTo('source');
      ctx.player.seek(item.region?.t ?? item.src[0]);
      return;
    }
    if (item.kind === 'edit') {
      const edit = ctx.edits.find((e) => e.id === item.edit);
      if (edit && item.render === ctx.job.render) return ctx.select(edit);
    }
    ctx.player.pause();
    ctx.player.switchTo('source');
    ctx.player.seek(item.region?.t ?? item.src[0]);
    if (item.kind === 'missed') {
      if (ctx.draft && ctx.draft.id !== item.id) {
        report(ctx.draft);
        toast('Save or discard the open draft first');
        return;
      }
      report(structuredClone(item));
    }
  };
  const draft = storage(key);
  if (draft) {
    ctx.player.seek(draft.region?.t ?? draft.src[0]);
    report(draft);
  } else if (ctx.selection) inspect(ctx.selection);
  else empty();
  return { inspect, tab };
}
