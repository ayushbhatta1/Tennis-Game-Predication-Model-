// Shared page behaviour: light/dark theme, card detail toggles, pressed
// state for filter buttons, live regions, and a fetch helper.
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

  // Fetch JSON and turn HTTP or parse failures into a plain message.
  window.fetchJSON = async function (url) {
    var resp;
    try {
      resp = await fetch(url);
    } catch (e) {
      throw new Error('Could not reach the server. Check your connection and try again.');
    }
    var data = null;
    try { data = await resp.json(); } catch (e) { /* not JSON */ }
    if (!resp.ok) {
      throw new Error((data && data.error) || 'The server returned an error (' + resp.status + ').');
    }
    if (!data) throw new Error('The server sent an unexpected response.');
    return data;
  };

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
      new MutationObserver(syncPressed).observe(el, { childList: true, subtree: true });
    });
    document.addEventListener('click', function (e) {
      var toggle = e.target.closest('.details-toggle');
      if (toggle) {
        var card = toggle.closest('.match-card, .parlay-card');
        var open = card.classList.toggle('expanded');
        toggle.setAttribute('aria-expanded', open ? 'true' : 'false');
      }
      if (e.target.closest('.pill, .filter-btn')) setTimeout(syncPressed, 0);
    });
    syncPressed();
  });
})();
