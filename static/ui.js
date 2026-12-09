// Shared page behaviour: light/dark theme, keyboard-accessible cards,
// pressed state for filter buttons, and live regions for loading results.
(function () {
  var KEY = 'tp-theme';
  var root = document.documentElement;
  try {
    var saved = localStorage.getItem(KEY);
    if (saved === 'light' || saved === 'dark') root.dataset.theme = saved;
  } catch (e) { /* storage unavailable: follow the system setting */ }

  function effectiveTheme() {
    if (root.dataset.theme) return root.dataset.theme;
    return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
  }

  function enhance(scope) {
    scope.querySelectorAll('.match-card, .parlay-card').forEach(function (card) {
      if (card.dataset.enhanced) return;
      card.dataset.enhanced = '1';
      card.setAttribute('role', 'button');
      card.setAttribute('tabindex', '0');
      card.setAttribute('aria-expanded', card.classList.contains('expanded') ? 'true' : 'false');
      card.addEventListener('click', function () {
        card.setAttribute('aria-expanded', card.classList.contains('expanded') ? 'true' : 'false');
      });
      card.addEventListener('keydown', function (e) {
        if (e.target !== card || (e.key !== 'Enter' && e.key !== ' ')) return;
        e.preventDefault();
        card.click();
      });
    });
    syncPressed();
  }

  function syncPressed() {
    document.querySelectorAll('.pill, .filter-btn[data-filter]').forEach(function (b) {
      b.setAttribute('aria-pressed', b.classList.contains('active') ? 'true' : 'false');
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    var inner = document.querySelector('.header-inner');
    if (inner) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'theme-toggle';
      var label = function () {
        var next = effectiveTheme() === 'dark' ? 'light' : 'dark';
        btn.textContent = next === 'light' ? 'Light mode' : 'Dark mode';
        btn.setAttribute('aria-label', 'Switch to ' + next + ' mode');
      };
      btn.addEventListener('click', function () {
        root.dataset.theme = effectiveTheme() === 'dark' ? 'light' : 'dark';
        try { localStorage.setItem(KEY, root.dataset.theme); } catch (e) { /* ignore */ }
        label();
      });
      label();
      inner.appendChild(btn);
    }

    document.querySelectorAll('[data-live]').forEach(function (el) {
      el.setAttribute('aria-live', 'polite');
      new MutationObserver(function () { enhance(el); }).observe(el, { childList: true, subtree: true });
    });
    document.addEventListener('click', function (e) {
      if (e.target.closest('.pill, .filter-btn')) setTimeout(syncPressed, 0);
    });
    enhance(document);
  });
})();
