import { $, all, api, dialog, error, esc, title, toast } from './ui.js';
import { time } from './timemap.js';

export const categories = {
  explicit_sex: 'Explicit scene',
  nudity: 'Nudity',
  intimate_scene: 'Intimacy',
  gore: 'Graphic violence',
  profanity: 'Profanity',
  background_sensitive: 'Sensitive background',
  subtitles: 'Subtitles',
  story_card: 'Story card',
  other: 'Other',
};
export const verdicts = {
  correct: 'Correct',
  false_positive: 'False positive',
  wrong_type: 'Wrong type of edit',
  insufficient_blur: 'Blur too weak',
  wrong_timing: 'Wrong timing',
  incomplete_mask: 'Incomplete mask',
  unnecessary_cut: 'Unnecessary cut',
  needs_improvement: 'Needs improvement',
};
const actions = {
  remove_scene: 'Remove scene',
  remove_and_summarise: 'Remove and summarise',
  blur_region: 'Blur area',
  enlarge_blur: 'Enlarge blur',
  better_tracking: 'Improve tracking',
  mute: 'Mute',
  beep: 'Beep',
  mask_subtitle: 'Mask subtitle',
  restore: 'Restore original',
};
export function fields(item) {
  return `<details><summary>Expected actions <span>${item.expected.length || ''}</span></summary>
    <div class="options">${Object.entries(actions)
      .map(
        ([key, label]) =>
          `<label><input type="checkbox" value="${key}" ${item.expected.includes(key) ? 'checked' : ''}>${label}</label>`,
      )
      .join('')}</div>
    </details><label for="note" class="label">Note</label>
    <textarea rows="3" id="note" placeholder="Add a note…">${esc(item.note)}</textarea>`;
}
export function bindFields(item, change) {
  $('note').oninput = () => {
    item.note = $('note').value;
    change(true);
  };
  all('.options input').forEach(
    (el) =>
      (el.onchange = () => {
        item.expected = all('.options input:checked').map((b) => b.value);
        document.querySelector('summary span').textContent = item.expected.length || '';
        change(false);
      }),
  );
}

export async function copy(url) {
  try {
    const text = await api(url);
    let done = false;
    try {
      await navigator.clipboard.writeText(text);
      done = true;
    } catch {
      /* Local browser permission. */
    }
    dialog(
      done ? 'Copied to clipboard' : 'Select and copy',
      '<textarea aria-label="Prompt" id="prompt" readonly></textarea>',
    );
    $('prompt').value = text;
    $('prompt').select();
    if (!done && document.execCommand('copy')) $('heading').textContent = 'Copied to clipboard';
  } catch (err) {
    error(err);
  }
}

export function feedback(ctx) {
  const url = ctx.base + '/feedback';
  let queue = Promise.resolve();
  function summary() {
    ctx.reviewed = new Map(
      ctx.items.filter((i) => i.render === ctx.job.render && i.kind === 'edit').map((i) => [i.edit, i]),
    );
    const count = ctx.edits.filter((e) => ctx.reviewed.has(e.id)).length;
    $('progress').textContent = `${count} of ${ctx.edits.length} reviewed`;
    $('count').textContent = ctx.items.length;
    ctx.timeline?.filter();
    if (!$('items').hidden) list();
  }
  function send(item, remove = false) {
    const snapshot = structuredClone(item);
    // Serialise writes so rapid verdict changes PATCH the first POST's id.
    const work = queue.then(async () => {
      const existing =
        item.id ||
        (item.kind === 'edit' && ctx.items.find((i) => i.render === item.render && i.edit === item.edit)?.id);
      const { id, created, updated, out, ...body } = snapshot;
      const saved = await api(
        url + (existing ? '/' + existing : ''),
        remove ? 'DELETE' : existing ? 'PATCH' : 'POST',
        remove ? undefined : body,
      );
      if (existing) ctx.items = ctx.items.filter((i) => i.id !== existing);
      if (saved) {
        item.id = saved.id;
        ctx.items.unshift(saved);
      }
      summary();
      return saved;
    });
    queue = work.catch(error);
    return work;
  }
  function list() {
    $('items').innerHTML =
      `<div class="exports row">
      <button class="outline" id="copyAll" ${ctx.items.some((i) => i.state === 'open') ? '' : 'disabled'}>Copy all open</button>
      <a href="${url}.json" download>Export JSON</a><a href="${url}.md" download>Export Markdown</a>
      </div>` +
      (ctx.items.length
        ? ctx.items
            .map(
              (item) => `<article>
      <div class="row label">${esc([item.id, item.render, item.edit].filter(Boolean).join(' · '))}
        <span class="push">${esc(item.state)}</span></div>
      <h3>${esc(verdicts[item.verdict] || title(item.verdict))} · ${esc(categories[item.category] || item.category)}</h3>
      <button class="mono jump" title="Jump to feedback">${item.src.map(time).join(' – ')}</button>
      <p>${esc(item.note)}</p>
      <div class="row"><button data-action="edit">Edit</button>
      <button data-action="state">${item.state === 'open' ? 'Resolve' : 'Reopen'}</button>
      <button data-action="copy">Copy feedback</button><button data-action="delete" class="push">Delete</button></div></article>`,
            )
            .join('')
        : '<p class="empty">Select a verdict or report missed content to add feedback.</p>');
    $('copyAll').onclick = () => copy(ctx.base + '/prompt?state=open');
    all('#items article').forEach((article, i) => {
      const item = ctx.items[i];
      article.querySelector('.jump').onclick = () => ctx.jump(item);
      article.querySelector('[data-action=edit]').onclick = () => ctx.jump(item, true);
      article.querySelector('[data-action=copy]').onclick = () => copy(url + '/' + item.id + '/prompt');
      article.querySelector('[data-action=state]').onclick = () =>
        send({ ...item, state: item.state === 'open' ? 'resolved' : 'open' })
          .then(() => ctx.refresh())
          .catch(() => {});
      article.querySelector('[data-action=delete]').onclick = async () => {
        try {
          await send(item, true);
          ctx.refresh(item);
          const { id, ...rest } = item;
          toast('Feedback deleted', 'Undo', () =>
            send(rest)
              .then(() => ctx.refresh())
              .catch(() => {}),
          );
        } catch {
          /* The write queue displays errors. */
        }
      };
    });
  }
  summary();
  return { send, list, settled: () => queue };
}
