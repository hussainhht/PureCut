export const $ = (id) => document.getElementById(id);
export const all = (selector) => [...document.querySelectorAll(selector)];
export const pressed = (node, value) => node.setAttribute('aria-pressed', !!value);
export const esc = (value) =>
  String(value ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('"', '&quot;');
export const title = (str) => (str ? str[0].toUpperCase() + str.slice(1).replaceAll('_', ' ') : '');
export const pct = (n) => (n == null ? 'Unknown' : Math.round(n * 100) + '%');
export function storage(key, value) {
  try {
    if (value === undefined) return JSON.parse(localStorage.getItem('pc-' + key));
    if (value === null) localStorage.removeItem('pc-' + key);
    else localStorage.setItem('pc-' + key, JSON.stringify(value));
  } catch {
    return null;
  }
}

export async function api(path, method = 'GET', body) {
  const response = await fetch(path, {
    method,
    body: JSON.stringify(body),
    headers: method === 'GET' ? {} : { 'Content-Type': 'application/json' },
  });
  if (response.status === 204) return;
  if (!response.ok) throw Error((await response.json().catch(() => ({}))).error || response.statusText);
  return response.headers.get('Content-Type')?.includes('text/plain') ? response.text() : response.json();
}

let timer;
export function toast(message, action, callback) {
  const node = $('toast');
  node.textContent = message;
  if (action) {
    const button = document.createElement('button');
    button.textContent = action;
    button.onclick = () => {
      node.hidden = true;
      callback();
    };
    node.append(button);
  }
  node.hidden = false;
  clearTimeout(timer);
  timer = setTimeout(() => (node.hidden = true), action ? 12000 : 4500);
}
export const error = (err) => toast(err.message || String(err));
export function dialog(heading, body) {
  const modal = document.querySelector('dialog');
  $('heading').textContent = heading;
  $('dialogBody').innerHTML = body;
  $('close').onclick = () => modal.close();
  if (!modal.open) modal.showModal();
  return modal;
}

const paths = {
  play: 'M6 4L19 12L6 20Z',
  pause: 'M6 4H9V20H6ZM15 4H18V20H15Z',
  prev: 'M5 4V20M19 5L9 12L19 19Z',
  next: 'M19 4V20M5 5L15 12L5 19Z',
  sound: 'M3 9H7L12 5V19L7 15H3ZM16 8Q20 12 16 16M19 5Q26 12 19 19',
  mute: 'M3 9H7L12 5V19L7 15H3ZM16 9L22 15M16 15L22 9',
  around: 'M6 4H3V20H6M18 4H21V20H18M10 8L16 12L10 16Z',
  loop: 'M3 12V9Q3 6 6 6H20L16 2M21 12V15Q21 18 18 18H4L8 22',
  full: 'M3 9V3H9M15 3H21V9M21 15V21H15M9 21H3V15',
  close: 'M5 5L19 19M19 5L5 19',
  plus: 'M4 12H20M12 4V20',
  minus: 'M4 12H20',
  eye: 'M2 12Q12 -3 22 12Q12 27 2 12ZM9 12A3 3 0 1 0 15 12A3 3 0 1 0 9 12',
  off: 'M3 3L21 21M3 9L2 12Q7 20 15 19M9 5Q16 3 22 12L20 15',
  tracks: 'M2 5H14M16 5H22M2 12H6M8 12H18M2 19H10M12 19H22',
  list: 'M3 5H5M8 5H21M3 12H5M8 12H21M3 19H5M8 19H21',
  both: 'M2 4H22V20H2ZM12 4V20',
  filter: 'M3 7H8M12 7H21M3 17H13M17 17H21M8 5H12V9H8ZM13 15H17V19H13Z',
  flag: 'M5 22V4H20L17 9L20 14H5',
  film: 'M3 3H21V21H3ZM7 3V21M17 3V21M3 9H7M3 15H7M17 9H21M17 15H21',
  keys: 'M2 5H22V19H2ZM5 9H7M9 9H11M13 9H15M17 9H19M5 12H7M9 12H11M13 12H15M17 12H19M8 15H16',
};
export function icon(name) {
  const fill = ['play', 'pause'].includes(name) ? 'currentColor' : 'none';
  return `<svg aria-hidden="true" width="18" height="18" viewBox="0 0 24 24" fill="${fill}" stroke="currentColor" stroke-width="1.6"><path d="${paths[name]}"/></svg>`;
}
export function setupIcons() {
  all('[data-icon]').forEach((node) => {
    if (!node.textContent) node.setAttribute('aria-label', node.title);
    node.insertAdjacentHTML('afterbegin', icon(node.dataset.icon));
  });
}
