// Escape text from the odds API or the search box before putting it in innerHTML
function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

let currentLeague = 'ALL';
let allPredictions = [];

document.querySelectorAll('.pill').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentLeague = btn.dataset.league;
    loadPredictions();
  });
});

// Search
const searchBox = document.getElementById('searchBox');
const searchClear = document.getElementById('searchClear');
const searchCount = document.getElementById('searchCount');

searchBox.addEventListener('input', () => {
  const q = searchBox.value.trim();
  searchClear.style.display = q ? 'flex' : 'none';
  filterMatches(q);
});

searchBox.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') {
    searchBox.value = '';
    searchClear.style.display = 'none';
    filterMatches('');
    searchBox.blur();
  }
});

searchClear.addEventListener('click', () => {
  searchBox.value = '';
  searchClear.style.display = 'none';
  filterMatches('');
  searchBox.focus();
});

function filterMatches(query) {
  if (!query) {
    renderGrid(allPredictions, 'No upcoming matches found for this filter. Try another league or refresh later.');
    searchCount.style.display = 'none';
    return;
  }
  const q = query.toLowerCase();
  const filtered = allPredictions.filter(p =>
    (p.home && p.home.name && p.home.name.toLowerCase().includes(q)) ||
    (p.away && p.away.name && p.away.name.toLowerCase().includes(q))
  );
  renderGrid(filtered, `No matches found for "${esc(query)}"`);
  searchCount.style.display = 'block';
  searchCount.textContent = `${filtered.length} of ${allPredictions.length} matches`;
}

// Update cards in place, keyed by match, so each card keeps its DOM node
function renderGrid(list, emptyMsg) {
  const grid = document.getElementById('matchesGrid');
  if (list.length === 0) {
    grid.innerHTML = `<div class="empty-state">${emptyMsg}</div>`;
    return;
  }
  const tpl = document.createElement('template');
  tpl.innerHTML = list.map(renderMatch).join('');
  const existing = new Map([...grid.querySelectorAll('.match-card[data-key]')].map(c => [c.dataset.key, c]));
  const next = [...tpl.content.children].map(card => {
    const old = existing.get(card.dataset.key);
    if (!old) return card;
    if (old.outerHTML !== card.outerHTML) {
      old.className = card.className;
      old.innerHTML = card.innerHTML;
    }
    return old;
  });
  grid.replaceChildren(...next);
}

function formatTime(isoStr) {
  if (!isoStr) return '';
  const d = new Date(isoStr);
  const now = new Date();
  const diffMs = d - now;
  const diffHrs = Math.floor(diffMs / 3600000);
  const diffMins = Math.floor((diffMs % 3600000) / 60000);

  const timeStr = d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
  const dateStr = d.toLocaleDateString([], { month: 'short', day: 'numeric' });

  if (diffMs < 0) return `Started \u00b7 ${dateStr} ${timeStr}`;
  if (diffHrs < 24) return `In ${diffHrs}h ${diffMins}m \u00b7 ${timeStr}`;
  return `${dateStr} \u00b7 ${timeStr}`;
}

function confClass(conf) {
  if (conf >= 70) return 'conf-high';
  if (conf >= 40) return 'conf-mid';
  return 'conf-low';
}

function cardKey(p) {
  const raw = p.event_id || `${p.home && p.home.name}-${p.away && p.away.name}-${p.starts_at}`;
  return 'm-' + String(raw).replace(/[^\w-]/g, '_');
}

function renderMatch(p) {
  const key = cardKey(p);
  // Use NN prediction when available, fall back to odds model
  const isWinnerHome = p.nn_winner ? p.nn_winner === 'home' : p.predicted_winner === 'home';
  const pickTag = '<span class="pick-tag">Model pick</span>';
  const homeWinClass = p.has_odds && isWinnerHome ? 'winner' : '';
  const awayWinClass = p.has_odds && !isWinnerHome ? 'winner' : '';
  const noOddsClass = p.has_odds ? '' : 'no-odds';

  let detailsHtml = '';
  if (p.has_odds) {
    // Value bets section
    let valueBetsHtml = '';
    if (p.value_bets && p.value_bets.length > 0) {
      const rows = p.value_bets.slice(0, 8).map(vb => `
        <div class="value-bet-row">
          <span style="color:var(--text-dim)">${esc(vb.bookmaker)}</span>
          <span>${esc(vb.player)}</span>
          <span>${esc(vb.book_odds)}</span>
          <span style="color:var(--text-muted)">${esc(vb.implied_prob)}% \u2192 ${esc(vb.predicted_prob)}%</span>
          <span class="edge-pill">+${esc(vb.edge)}%</span>
          ${vb.confirmed_by ? `<span style="font-size:0.75rem;color:var(--green);font-weight:600">${esc(vb.confirmed_by)}</span>` : ''}
        </div>
      `).join('');
      valueBetsHtml = `
        <div class="details-section">
          <h4>Model estimate above market price (5+ pt gap)</h4>
          <div class="value-bets-list">${rows}</div>
        </div>
      `;
    }

    // Bookmaker comparison
    let bkHtml = '';
    if (p.bookmakers && p.bookmakers.length > 0) {
      const bkRows = p.bookmakers.map(bk => `
        <div class="bk-row">
          <span class="bk-name">${esc(bk.name)}</span>
          <span>${esc(bk.home_odds)} / ${esc(bk.away_odds)}</span>
        </div>
      `).join('');
      bkHtml = `
        <div class="details-section">
          <h4>Odds by Sportsbook</h4>
          <div class="bookmakers-grid">${bkRows}</div>
        </div>
      `;
    }

    if (valueBetsHtml || bkHtml) {
      detailsHtml = `<div class="match-details" id="${key}-details">${valueBetsHtml}${bkHtml}</div>`;
    }
  }

  let footerHtml = '';
  if (p.has_odds) {
    const valueCount = (p.value_bets || []).length;
    const confDotClass = confClass(p.confidence || 0);
    const dir = p.movement && p.movement.direction;
    const movementHtml = p.movement
      ? `<span class="movement-badge ${dir === 'home' ? 'up' : dir === 'away' ? 'down' : ''}">${dir === 'home' ? '\u2191' : dir === 'away' ? '\u2193' : '\u2194'} ${esc(p.movement.magnitude)}% shift</span>`
      : '';
    const toggleHtml = detailsHtml
      ? `<button type="button" class="details-toggle" aria-expanded="false" aria-controls="${key}-details">Odds details</button>`
      : '';

    footerHtml = `
      <div class="match-footer">
        <div class="confidence-badge">
          <span class="conf-dot ${confDotClass}" aria-hidden="true"></span>
          ${esc(p.confidence || 0)}% model estimate \u00b7 ${esc(p.num_bookmakers || 0)} books
        </div>
        <div style="display:flex;gap:0.5rem;align-items:center;flex-wrap:wrap">
          ${movementHtml}
          ${valueCount > 0 ? `<span class="value-badge">${valueCount} model edge${valueCount > 1 ? 's' : ''}</span>` : ''}
          ${toggleHtml}
        </div>
      </div>
    `;
  }

  return `
    <div class="match-card ${noOddsClass}" data-key="${key}">
      <div class="match-top">
        <span class="match-league">${esc(p.league || 'TENNIS')}</span>
        <span class="match-time">${formatTime(p.starts_at)}</span>
      </div>
      <div class="match-body">
        <div class="player home">
          <div class="player-name ${homeWinClass}">${esc(p.home.name)}</div>
          ${homeWinClass ? pickTag : ''}
          ${p.has_odds ? `<div class="player-odds">Book <strong>${esc(p.home.book_odds)}</strong> &middot; Fair <span class="fair">${esc(p.home.fair_odds)}</span></div>` : ''}
        </div>
        <div class="vs-section">
          ${p.has_odds ? `
            <div class="vs-text">ODDS MODEL</div>
            <div class="prob-bar-container" aria-hidden="true">
              <div class="prob-bar-home" style="width:${esc(p.home.win_prob)}%"></div>
              <div class="prob-bar-away" style="width:${esc(p.away.win_prob)}%"></div>
            </div>
            <div class="prob-labels">
              <span class="prob-home">${esc(p.home.win_prob)}%</span>
              <span class="prob-away">${esc(p.away.win_prob)}%</span>
            </div>
            ${p.nn_home_prob ? `
              <div class="vs-text" style="margin-top:0.5rem;color:var(--nn-home)">NEURAL NET</div>
              <div class="prob-bar-container" aria-hidden="true">
                <div class="prob-bar-home" style="width:${esc(p.nn_home_prob)}%;background:var(--nn-home)"></div>
                <div class="prob-bar-away" style="width:${esc(p.nn_away_prob)}%;background:var(--nn-away)"></div>
              </div>
              <div class="prob-labels">
                <span style="color:var(--nn-home)">${esc(p.nn_home_prob)}%</span>
                <span style="color:var(--nn-away)">${esc(p.nn_away_prob)}%</span>
              </div>
            ` : ''}
            ${p.mega_home_prob ? `
              <div class="vs-text" style="margin-top:0.5rem;color:var(--mega-home)">MEGA ENSEMBLE</div>
              <div class="prob-bar-container" aria-hidden="true">
                <div class="prob-bar-home" style="width:${esc(p.mega_home_prob)}%;background:var(--mega-home)"></div>
                <div class="prob-bar-away" style="width:${esc(p.mega_away_prob)}%;background:var(--mega-away)"></div>
              </div>
              <div class="prob-labels">
                <span style="color:var(--mega-home)">${esc(p.mega_home_prob)}%</span>
                <span style="color:var(--mega-away)">${esc(p.mega_away_prob)}%</span>
              </div>
            ` : ''}
          ` : `<div style="color:var(--text-muted);font-size:0.8rem">No odds yet</div>`}
        </div>
        <div class="player away">
          <div class="player-name ${awayWinClass}">${esc(p.away.name)}</div>
          ${awayWinClass ? pickTag : ''}
          ${p.has_odds ? `<div class="player-odds">Book <strong>${esc(p.away.book_odds)}</strong> &middot; Fair <span class="fair">${esc(p.away.fair_odds)}</span></div>` : ''}
        </div>
      </div>
      ${footerHtml}
      ${detailsHtml}
    </div>
  `;
}

// A background refresh must not move content the user is reading or using
function userIsInGrid() {
  const grid = document.getElementById('matchesGrid');
  return Boolean(grid.querySelector('.match-card.expanded')) || grid.contains(document.activeElement);
}

// Each load takes a token; only the newest may write to the page, so a slow
// auto-refresh for an old league cannot overwrite the view after a switch.
let loadSeq = 0;
let manualLoads = 0;
let lastLoadedAt = 0;

async function loadPredictions(auto = false) {
  if (auto && (manualLoads > 0 || userIsInGrid())) return;
  const token = ++loadSeq;
  if (!auto) manualLoads++;
  const grid = document.getElementById('matchesGrid');
  const btn = document.querySelector('.refresh-btn');
  const updateStatus = document.getElementById('updateStatus');
  btn.classList.add('loading');
  btn.textContent = 'Loading...';
  if (!auto) grid.innerHTML = '<div class="loading-state"><div class="spinner"></div><div>Loading predictions...</div></div>';

  try {
    const data = await fetchJSON(`/api/predictions?league=${encodeURIComponent(currentLeague)}`);
    if (token !== loadSeq) return;
    if (!data.success) throw new Error(data.error || 'API error');
    if (auto && userIsInGrid()) return;

    const predictions = data.predictions;
    allPredictions = predictions;

    // Stats
    const withOdds = predictions.filter(p => p.has_odds);
    const totalValue = withOdds.reduce((sum, p) => sum + (p.value_bets || []).length, 0);
    const avgConf = withOdds.length
      ? Math.round(withOdds.reduce((sum, p) => sum + (p.confidence || 0), 0) / withOdds.length)
      : 0;

    document.getElementById('statMatches').textContent = predictions.length;
    document.getElementById('statOdds').textContent = withOdds.length;
    document.getElementById('statValue').textContent = totalValue;
    document.getElementById('statConf').textContent = avgConf + '%';
    document.getElementById('offlineNotice').hidden = !data.offline;

    // Apply current search filter if any
    filterMatches(searchBox.value.trim());
    lastLoadedAt = Date.now();
    updateStatus.textContent = `Updated ${new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}`;
  } catch (err) {
    if (token !== loadSeq) return;
    if (auto) {
      updateStatus.textContent = 'Update failed; showing earlier data.';
      return;
    }
    grid.innerHTML = `<div class="error-state" role="alert">Could not load predictions: ${esc(err.message)} <button type="button" class="refresh-btn">Try again</button></div>`;
    grid.querySelector('.error-state button').addEventListener('click', () => loadPredictions());
  } finally {
    if (!auto) manualLoads--;
    // Leave the button alone while a manual load is still running.
    if (manualLoads === 0) {
      btn.classList.remove('loading');
      btn.textContent = 'Refresh';
    }
  }
}

// Status check
async function checkStatus() {
  const dot = document.getElementById('statusDot');
  const text = document.getElementById('statusText');
  let label, colour, detail = '';
  try {
    const s = await fetchJSON('/api/status');
    label = s.api_live ? 'Live data' : 'Offline (cached data)';
    colour = s.api_live ? 'var(--green)' : 'var(--yellow)';
    detail = ` | ${s.cached_events} cached events | NN: ${s.nn_model_loaded ? 'yes' : 'no'} | Mega: ${s.mega_model_loaded ? 'yes' : 'no'}`;
  } catch (e) {
    label = 'Status unavailable';
    colour = 'var(--red)';
  }
  dot.style.background = colour;
  dot.setAttribute('aria-label', `Data source: ${label}`);
  dot.title = label + detail;
  text.textContent = label;
}

// Auto-refresh every 2 minutes, but not while the tab is hidden; on return,
// refresh once if the data is older than that.
const REFRESH_MS = 120000;
loadPredictions();
checkStatus();
setInterval(() => { if (!document.hidden) loadPredictions(true); }, REFRESH_MS);
document.addEventListener('visibilitychange', () => {
  if (!document.hidden && Date.now() - lastLoadedAt >= REFRESH_MS) loadPredictions(true);
});

document.getElementById('refreshBtn').addEventListener('click', () => loadPredictions());
