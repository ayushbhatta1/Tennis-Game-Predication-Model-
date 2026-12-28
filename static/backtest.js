let currentPeriod = 'all';
let currentFilter = 'all';

document.querySelectorAll('#periodPills .pill').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#periodPills .pill').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    currentPeriod = btn.dataset.period;
    loadBacktest();
  });
});

function pct(n) { return n + '%'; }

function escapeText(value) {
  const span = document.createElement('span');
  span.textContent = String(value ?? '');
  return span.innerHTML;
}

// Quote-escaping variant for values placed inside HTML attributes.
function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

function renderBacktest(data) {
  if (data.empty) {
    document.getElementById('content').innerHTML =
      `<div class="empty-state">${escapeText(data.message || 'No completed matches to test yet')}</div>`;
    return;
  }
  const s = data.summary;
  if (!s.total_matches) {
    document.getElementById('content').innerHTML =
      '<div class="empty-state">No settled matches have verified opening quotes and result timestamps in this period. <a href="/research">View tournament research</a>.</div>';
    return;
  }
  let html = '';
  // Hero stats
  html += `
    <div class="hero-stats">
      <div class="hero-card" style="border-color:var(--green)">
        <div class="label">Opening-odds model accuracy</div>
        <div class="value">${escapeText(s.opening_odds_accuracy)}%</div>
        <div class="sub">${s.correct.toLocaleString()} correct in ${s.total_matches.toLocaleString()} settled matches</div>
      </div>
      <div class="hero-card">
        <div class="label">Model-edge bets (simulated)</div>
        <div class="value yellow">${s.total_value_bets.toLocaleString()}</div>
        <div class="sub">Win rate: ${escapeText(s.value_win_rate)}% | ROI: ${s.value_roi > 0 ? '+' : ''}${escapeText(s.value_roi)}%</div>
      </div>
      <div class="hero-card">
        <div class="label">Upsets Missed</div>
        <div class="value red">${escapeText(s.num_upsets)}</div>
        <div class="sub">Predicted 60%+ favorite lost</div>
      </div>
    </div>
  `;

  // Neural Network Comparison
  const nn = data.nn_stats;
  if (nn && nn.available) {
    html += `
      <div class="section">
        <div class="section-title">Neural Network vs Odds Model</div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:0.75rem;margin-bottom:1rem">
          <div class="hero-card" style="border-color:var(--green)">
            <div class="label">Odds Model (Opening Odds)</div>
            <div class="value green">${(100 * data.nn_baseline_correct / nn.total).toFixed(1)}%</div>
            <div class="sub">${nn.total.toLocaleString()} paired matches</div>
          </div>
          <div class="hero-card" style="border-color:var(--purple)">
            <div class="label">Neural Network (Opening Odds)</div>
            <div class="value purple">${escapeText(nn.opening_accuracy)}%</div>
            <div class="sub">${nn.opening_total.toLocaleString()} matches</div>
          </div>
        </div>
    `;

    html += `</div>`;
  }

  // Mega Ensemble Comparison
  const mega = data.mega_stats;
  if (mega && mega.available) {
    html += `
      <div class="section">
        <div class="section-title">Mega model replay</div>
        <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:0.75rem">
          <div class="hero-card">
            <div class="label">Odds model on the same matches</div>
            <div class="value">${(100 * data.mega_baseline_correct / mega.total).toFixed(1)}%</div>
            <div class="sub">${mega.total.toLocaleString()} paired matches</div>
          </div>
          <div class="hero-card" style="border-color:var(--blue)">
            <div class="label">Mega model</div>
            <div class="value blue">${escapeText(mega.accuracy)}%</div>
            <div class="sub">${mega.total.toLocaleString()} matches</div>
          </div>
        </div>
      </div>
    `;
  }

  // Yearly Breakdown
  if (data.yearly_stats && Object.keys(data.yearly_stats).length > 0) {
    html += `<div class="section"><div class="section-title">Accuracy by Year</div><div class="yearly-grid">`;
    for (const [year, ys] of Object.entries(data.yearly_stats).sort()) {
      const color = ys.accuracy >= 68 ? 'green' : ys.accuracy >= 62 ? 'yellow' : 'red';
      html += `
        <div class="year-card">
          <div class="year">${escapeText(year)}</div>
          <div class="acc ${color}">${escapeText(ys.accuracy)}%</div>
          <div class="count">${escapeText(ys.correct)} / ${escapeText(ys.total)} matches</div>
        </div>
      `;
    }
    html += `</div></div>`;
  }

  // Monthly Accuracy Chart
  if (data.monthly_accuracy && data.monthly_accuracy.length > 1) {
    const maxAcc = 100;
    const minDisplay = 40;
    html += `<div class="section"><div class="section-title">Monthly Accuracy Trend</div><div class="monthly-chart" aria-hidden="true">`;
    html += `<div class="chart-bars" style="position:relative">`;
    // Reference lines
    html += `<div class="chart-baseline" style="bottom:${((50-minDisplay)/(maxAcc-minDisplay))*100}%">50%</div>`;
    html += `<div class="chart-baseline" style="bottom:${((70-minDisplay)/(maxAcc-minDisplay))*100}%">70%</div>`;
    for (const m of data.monthly_accuracy) {
      const barH = Math.max(2, ((m.accuracy - minDisplay) / (maxAcc - minDisplay)) * 100);
      const color = m.accuracy >= 68 ? 'var(--green)' : m.accuracy >= 62 ? 'var(--yellow)' : 'var(--red)';
      const label = m.month.slice(2); // "24-03"
      html += `
        <div class="chart-bar-wrap">
          <div class="chart-bar" style="height:${barH}%;background:${color}">
            <div class="tooltip">${escapeText(m.month)}: ${escapeText(m.accuracy)}% (${escapeText(m.total)} matches)</div>
          </div>
          <span class="chart-label">${escapeText(label)}</span>
        </div>
      `;
    }
    html += `</div></div>`;
    html += `<table class="sr-only"><caption>Monthly accuracy</caption><thead><tr><th scope="col">Month</th><th scope="col">Accuracy</th><th scope="col">Matches</th></tr></thead><tbody>`;
    for (const m of data.monthly_accuracy) {
      html += `<tr><th scope="row">${escapeText(m.month)}</th><td>${escapeText(m.accuracy)}%</td><td>${escapeText(m.total)}</td></tr>`;
    }
    html += `</tbody></table></div>`;
  }

  // League Breakdown
  if (data.league_stats) {
    html += `<div class="section"><div class="section-title">Accuracy by League</div><div class="league-grid">`;
    const lgColors = { ATP: 'green', WTA: 'purple' };
    for (const [lg, ls] of Object.entries(data.league_stats)) {
      if (ls.total === 0) continue;
      html += `
        <div class="league-card">
          <div class="league-name ${lgColors[lg] || ''}">${escapeText(lg)}</div>
          <div class="league-acc ${lgColors[lg] || ''}">${escapeText(ls.accuracy)}%</div>
          <div class="league-count">${escapeText(ls.correct)} / ${escapeText(ls.total)} matches</div>
        </div>
      `;
    }
    html += `</div></div>`;
  }

  // Calibration
  html += `<div class="section"><div class="section-title">Calibration &mdash; Predicted vs Actual Win Rate</div><div class="calibration-grid">`;
  for (const [range, d] of Object.entries(data.calibration)) {
    if (d.total === 0) continue;
    html += `
      <div class="cal-card">
        <div class="range">${escapeText(range)}% predicted</div>
        <div class="cal-bar-container">
          <div class="cal-bar-predicted" style="width:${esc(d.avg_predicted_pct)}%"></div>
          <div class="cal-bar-actual" style="width:${esc(d.actual_pct)}%"></div>
        </div>
        <div class="cal-labels">
          <span class="predicted">Pred: ${escapeText(d.avg_predicted_pct)}%</span>
          <span class="actual">Actual: ${escapeText(d.actual_pct)}%</span>
        </div>
        <div class="cal-count">${escapeText(d.total)} matches</div>
      </div>
    `;
  }
  html += `</div></div>`;

  // Confidence Accuracy
  html += `<div class="section"><div class="section-title">Accuracy by model-estimate band</div><div class="conf-grid">`;
  const confLabels = { high: 'High (70%+)', medium: 'Medium (40-70%)', low: 'Low (<40%)' };
  const confColors = { high: 'green', medium: 'yellow', low: 'red' };
  for (const [key, d] of Object.entries(data.confidence_accuracy)) {
    html += `
      <div class="conf-card">
        <div class="conf-level ${confColors[key] || ''}">${escapeText(confLabels[key] || key)}</div>
        <div class="conf-acc ${confColors[key] || ''}">${escapeText(d.accuracy)}%</div>
        <div class="conf-count">${escapeText(d.correct)} / ${escapeText(d.total)} matches</div>
      </div>
    `;
  }
  html += `</div></div>`;

  // Value Bets Results
  if (data.value_bets && data.value_bets.length > 0) {
    html += `<div class="section"><div class="section-title">Simulated model-edge bets (up to 50)</div><div class="table-container"><div class="table-scroll"><table class="results-table">`;
    html += `<thead><tr><th class="sticky-col">Match</th><th>Book</th><th>Player</th><th>Odds</th><th>Edge</th><th>Result</th><th>P/L</th></tr></thead><tbody>`;
    for (const vb of data.value_bets) {
      const wonClass = vb.won ? 'profit-positive' : 'profit-negative';
      const badge = vb.won ? '<span class="result-badge result-correct">WON</span>' : '<span class="result-badge result-wrong">LOST</span>';
      html += `<tr>
        <td class="sticky-col" style="color:var(--text-dim)">${escapeText(vb.match)}</td>
        <td style="text-transform:capitalize">${escapeText(vb.bookmaker)}</td>
        <td>${escapeText(vb.player)}</td>
        <td>${escapeText(vb.odds)}</td>
        <td><span style="color:var(--yellow)">+${escapeText(vb.edge)}%</span></td>
        <td>${badge}</td>
        <td class="${wonClass}">${vb.profit > 0 ? '+' : ''}${escapeText(vb.profit)}u</td>
      </tr>`;
    }
    html += `</tbody></table></div></div></div>`;
  }

  // Match Results - store globally, render paginated (most recent first)
  window._allMatches = data.matches.slice().reverse();
  window._currentFilter = 'all';
  window._currentPage = 0;
  window._pageSize = 100;

  html += `
    <div class="section">
      <div class="section-title">Match Results (newest first)</div>
      <div class="table-container">
        <div class="table-controls">
          <div class="table-filter">
            <button class="filter-btn active" data-filter="all">All (${data.matches.length})</button>
            <button class="filter-btn" data-filter="correct">Correct (${data.matches.filter(m=>m.correct).length})</button>
            <button class="filter-btn" data-filter="wrong">Wrong (${data.matches.filter(m=>!m.correct).length})</button>
            <button class="filter-btn" data-filter="upset">Upsets (${data.matches.filter(m=>m.upset).length})</button>
          </div>
          <div id="pageInfo" style="font-size:0.75rem;color:var(--text-muted)"></div>
        </div>
        <div class="table-scroll">
          <table class="results-table">
            <thead><tr>
              <th class="sticky-col">Match</th>
              <th>Date</th>
              <th>League</th>
              <th>Predicted</th>
              <th>Prob</th>
              <th>Actual</th>
              <th>Result</th>
              <th>NN</th>
            </tr></thead>
            <tbody id="matchesBody"></tbody>
          </table>
        </div>
        <div style="display:flex;justify-content:center;gap:0.5rem;padding:0.75rem">
          <button class="filter-btn" id="prevBtn">Previous</button>
          <button class="filter-btn" id="nextBtn">Next</button>
        </div>
      </div>
    </div>
  `;

  document.getElementById('content').innerHTML = html;
  document.getElementById('prevBtn').addEventListener('click', () => changePage(-1));
  document.getElementById('nextBtn').addEventListener('click', () => changePage(1));
  renderMatchPage();

  // Wire up filter buttons
  document.querySelectorAll('.filter-btn[data-filter]').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.filter-btn[data-filter]').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      window._currentFilter = btn.dataset.filter;
      window._currentPage = 0;
      renderMatchPage();
    });
  });
}

function getFilteredMatches() {
  const f = window._currentFilter;
  if (f === 'all') return window._allMatches;
  if (f === 'correct') return window._allMatches.filter(m => m.correct);
  if (f === 'wrong') return window._allMatches.filter(m => !m.correct);
  if (f === 'upset') return window._allMatches.filter(m => m.upset);
  return window._allMatches;
}

function renderMatchPage() {
  const filtered = getFilteredMatches();
  const start = window._currentPage * window._pageSize;
  const end = Math.min(start + window._pageSize, filtered.length);
  const page = filtered.slice(start, end);
  const totalPages = Math.ceil(filtered.length / window._pageSize);

  let rows = '';
  for (const m of page) {
    const badge = m.correct
      ? '<span class="result-badge result-correct">CORRECT</span>'
      : m.upset
        ? '<span class="result-badge result-upset">UPSET</span>'
        : '<span class="result-badge result-wrong">WRONG</span>';
    const date = m.date ? new Date(m.date).toLocaleDateString([], {month:'short', day:'numeric', year:'numeric'}) : '';
    const nnBadge = m.nn_correct === true
      ? '<span class="result-badge result-nn">NN correct</span>'
      : m.nn_correct === false
        ? '<span class="result-badge result-nn">NN wrong</span>'
        : '<span style="color:var(--text-muted);font-size: 0.75rem">-</span>';
    rows += `<tr>
      <td class="sticky-col">${escapeText(m.home)} vs ${escapeText(m.away)}</td>
      <td style="color:var(--text-muted)">${date}</td>
      <td><span class="result-badge ${m.league==='ATP'?'result-correct':'result-nn'}">${escapeText(m.league)}</span></td>
      <td style="font-weight:600">${escapeText(m.predicted_winner)}</td>
      <td>${escapeText(m.predicted_prob)}%</td>
      <td style="font-weight:600;color:${m.correct ? 'var(--green)' : 'var(--red)'}">${escapeText(m.actual_winner)}</td>
      <td>${badge}</td>
      <td>${nnBadge}</td>
    </tr>`;
  }
  document.getElementById('matchesBody').innerHTML = rows;
  document.getElementById('pageInfo').textContent = `${start+1}-${end} of ${filtered.length} (page ${window._currentPage+1}/${totalPages})`;
  document.getElementById('prevBtn').disabled = window._currentPage === 0;
  document.getElementById('nextBtn').disabled = end >= filtered.length;
}

function changePage(dir) {
  const filtered = getFilteredMatches();
  const totalPages = Math.ceil(filtered.length / window._pageSize);
  window._currentPage = Math.max(0, Math.min(totalPages - 1, window._currentPage + dir));
  renderMatchPage();
}

async function loadBacktest() {
  const content = document.getElementById('content');
  content.innerHTML = `
    <div class="loading-state">
      <div class="spinner"></div>
      <div>Running backtest... fetching historical data</div>
      <div style="margin-top:0.5rem;font-size:0.8rem;color:var(--text-muted)">First run fetches all historical data and may take 1-2 minutes. Subsequent loads are cached.</div>
    </div>
  `;

  try {
    const data = await fetchJSON(`/api/backtest?period=${encodeURIComponent(currentPeriod)}`);
    if (!data.success) throw new Error(data.error || 'Backtest failed');
    renderBacktest(data);
  } catch (err) {
    content.innerHTML = `<div class="error-state" role="alert">Backtest failed: ${escapeText(err.message)} <button type="button" class="filter-btn">Try again</button></div>`;
    content.querySelector('.error-state button').addEventListener('click', () => loadBacktest());
  }
}

loadBacktest();
