import { $, all, dialog } from './ui.js';

const shortcuts = [
  ['Space', 'Play or pause'],
  ['← / →', 'Skip five seconds'],
  ['Shift + ← / →', 'Skip one second'],
  [', / .', 'Previous or next frame'],
  ['J / L', 'Previous or next edit'],
  ['Shift + L', 'Next unreviewed'],
  ['A / B / C', 'Original, filtered or side by side'],
  ['T', 'Toggle original and filtered'],
  ['S / M', 'Switch sound or mute'],
  ['I / O', 'Mark missed start or end'],
  ['F', 'Fullscreen'],
  ['+ / − / 0', 'Zoom in, out or fit'],
  ['R / E', 'Loop or play around edit'],
  ['1 – 8', 'Set verdict'],
  ['? / Esc', 'Show or close shortcuts'],
];
export function keys(ctx) {
  $('keys').onclick = () =>
    dialog(
      'Keyboard shortcuts',
      shortcuts.map(([key, text]) => `<div class="row shortcut"><kbd>${key}</kbd>${text}</div>`).join(''),
    );
  document.onkeydown = (e) => {
    if (
      e.defaultPrevented ||
      e.ctrlKey ||
      e.altKey ||
      e.metaKey ||
      e.target.closest('input,textarea,select,[contenteditable],dialog') ||
      document.querySelector(':popover-open')
    )
      return;
    const key = e.key.toLowerCase();
    if (key === '?') {
      e.preventDefault();
      $('keys').click();
      return;
    }
    if (!ctx.player) return;
    if (key === 'escape' && $('draw')?.ariaPressed === 'true') {
      $('draw').click();
      return;
    }
    const buttons = {
      ' ': 'play',
      j: 'prev',
      l: 'next',
      s: 'sound',
      m: 'mute',
      f: 'full',
      '+': 'plus',
      '=': 'plus',
      '-': 'minus',
      0: 'fit',
      r: 'loop',
      e: 'around',
    };
    const views = { a: 'source', b: 'output', c: 'both', t: ctx.player.view === 'source' ? 'output' : 'source' };
    if (key === 'l' && e.shiftKey) ctx.navigate(1, true);
    else if (Object.hasOwn(buttons, key)) $(buttons[key]).click();
    else if (Object.hasOwn(views, key)) ctx.player.switchTo(views[key]);
    else if (key === 'arrowleft' || key === 'arrowright')
      ctx.player.skip((key === 'arrowright' ? 1 : -1) * (e.shiftKey ? 1 : 5));
    else if (key === ',' || key === '.') ctx.player.step(key === '.' ? 1 : -1);
    else if (key === 'i' || key === 'o') ctx.mark(key === 'o' ? 1 : 0);
    else if (/^[1-8]$/.test(key) && !$('panel').hidden) all('[data-verdict]')[+key - 1]?.click();
    else return;
    e.preventDefault();
  };
}
