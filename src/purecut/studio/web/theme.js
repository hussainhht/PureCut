// A blocking, local script restores the theme before the first paint under CSP.
(() => {
  const root = document.documentElement;
  let wanted = 'dark',
    reveal;
  try {
    if (localStorage.getItem('pc-theme') === 'light') wanted = 'light';
  } catch {}
  root.dataset.theme = wanted;
  document.addEventListener('DOMContentLoaded', () => {
    const button = document.getElementById('theme');
    function announce() {
      button.ariaLabel = button.title = 'Switch to ' + (wanted === 'light' ? 'dark' : 'light') + ' theme';
      button.setAttribute('aria-pressed', wanted === 'light');
    }
    function paint() {
      root.dataset.theme = wanted;
      document.dispatchEvent(new Event('themechange'));
    }
    announce();
    button.onclick = () => {
      wanted = wanted === 'light' ? 'dark' : 'light';
      try {
        localStorage.setItem('pc-theme', wanted);
      } catch {}
      announce();
      if (reveal) {
        reveal.forEach((anim) => anim.reverse());
        return;
      }
      if (
        !document.startViewTransition ||
        window.self !== top ||
        matchMedia('(prefers-reduced-motion: reduce)').matches
      )
        return paint();
      const rect = button.getBoundingClientRect();
      const x = rect.x + rect.width / 2,
        y = rect.y + rect.height / 2;
      const r = Math.ceil(Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y))) + 4;
      const rim = document.createElement('div');
      rim.id = 'rim';
      document.body.append(rim);
      const transition = document.startViewTransition(paint);
      reveal = [];
      transition.ready
        .then(() => {
          const run = (pseudoElement, frames) =>
            root.animate(frames, {
              duration: 720,
              easing: 'cubic-bezier(.65,0,.35,1)',
              fill: 'both',
              pseudoElement,
            });
          reveal.push(
            run(
              '::view-transition-new(root)',
              [0, r].map((n) => ({ clipPath: `circle(${n}px at ${x}px ${y}px)` })),
            ),
            run(
              '::view-transition-group(rim)',
              [0, r].map((n) => ({
                width: n * 2 + 'px',
                height: n * 2 + 'px',
                transform: `translate(${x - n}px,${y - n}px)`,
              })),
            ),
          );
          reveal[0].onfinish = paint;
        })
        .catch(() => {});
      transition.finished.finally(() => {
        reveal.forEach((a) => a.cancel());
        reveal = null;
        rim.remove();
        paint();
      });
    };
  });
})();
