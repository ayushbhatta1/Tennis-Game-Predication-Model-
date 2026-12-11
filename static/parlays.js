// Escape API text before it goes into innerHTML
function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
}

function formatTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  return d.toLocaleString([], {month:'short', day:'numeric', hour:'2-digit', minute:'2-digit'});
}

function renderParlay(p, idx, sectionKey) {
  const picks = p.legs.map(l => esc(String(l.pick).split(' ').pop())).join(' + ');
  const evBadge = p.ev_pct >= 0
    ? `<span class="parlay-badge badge-ev-pos">EV +${esc(p.ev_pct)}%</span>`
    : `<span class="parlay-badge badge-ev-neg">EV ${esc(p.ev_pct)}%</span>`;

  let legsHtml = `<div class="leg-row" style="font-weight:600;color:var(--text-muted);font-size: 0.75rem;border-bottom:1px solid var(--border)">
    <div>PICK</div><div>MODEL %</div><div>BOOK %</div><div>BEST ODDS</div><div>VIG</div>
  </div>`;
  for (const leg of p.legs) {
    legsHtml += `
      <div class="leg-row">
        <div>
          <div class="leg-pick">${esc(leg.pick)}</div>
          <div class="leg-vs">vs ${esc(leg.opponent)} &middot; ${esc(leg.league)} &middot; ${formatTime(leg.starts_at)}</div>
          <div style="font-size: 0.75rem;color:var(--text-muted);margin-top:0.15rem">Best @ ${esc(leg.best_book)}</div>
        </div>
        <div style="color:var(--green)">${esc(leg.model_prob)}%</div>
        <div style="color:var(--text-muted)">${esc(leg.book_implied)}%</div>
        <div><strong>${esc(leg.book_odds)}</strong></div>
        <div><span class="leg-edge edge-neg">${esc(leg.vig)}% vig</span></div>
      </div>`;
  }

  const bodyId = `parlay-${idx}-${String(sectionKey).replace(/[^\w-]/g, '_')}`;
  return `
    <div class="parlay-card ${p.ev_pct >= 0 ? 'positive-ev' : 'negative-ev'}">
      <div class="parlay-header">
        <div class="parlay-title">
          <span class="parlay-badge badge-legs">${esc(p.num_legs)}-LEG</span>
          ${evBadge}
          <div>
            <div class="parlay-headline">${picks}</div>
            <div class="parlay-sub">Model estimate: ${esc(p.true_prob)}% &middot; Odds: ${esc(p.parlay_odds)} (${esc(p.decimal_odds)}x)</div>
          </div>
        </div>
        <div class="parlay-numbers">
          <div class="parlay-num">
            <div class="n-label">Illustrative stake</div>
            <div class="n-value">$${esc(p.suggested_bet)}</div>
          </div>
          <div class="parlay-num">
            <div class="n-label">Payout if all win</div>
            <div class="n-value">$${esc(p.potential_payout)}</div>
          </div>
          <div class="parlay-num">
            <div class="n-label">Profit if all win</div>
            <div class="n-value">+$${esc(p.potential_profit)}</div>
          </div>
          <button type="button" class="details-toggle" aria-expanded="false" aria-controls="${bodyId}">Odds details</button>
        </div>
        <div class="illustrative">Illustrative only, not betting advice.</div>
      </div>
      <div class="parlay-body" id="${bodyId}">
        ${legsHtml}
        <div class="bet-box">
          <div class="bet-item"><div class="b-label">Combined Odds</div><div class="b-value">${esc(p.parlay_odds)} (${esc(p.decimal_odds)}x)</div></div>
          <div class="bet-item"><div class="b-label">Model estimate (all legs)</div><div class="b-value green">${esc(p.true_prob)}%</div></div>
          <div class="bet-item"><div class="b-label">Book Implied</div><div class="b-value" style="color:var(--text-muted)">${esc(p.implied_prob)}%</div></div>
          <div class="bet-item"><div class="b-label">Total Vig</div><div class="b-value red">${esc(p.total_vig)}%</div></div>
          <div class="bet-item"><div class="b-label">EV per $1</div><div class="b-value ${p.ev_pct >= 0 ? 'green' : 'red'}">${p.ev_pct >= 0 ? '+' : ''}${esc(p.ev_pct)}%</div></div>
          <div class="bet-item"><div class="b-label">Avg Leg Prob</div><div class="b-value">${esc(p.avg_leg_prob)}%</div></div>
        </div>
      </div>
    </div>`;
}

function renderSection(title, parlays, emptyMsg, sectionKey) {
  if (!parlays || parlays.length === 0) return `<div style="color:var(--text-muted);font-size:0.85rem;margin-bottom:1rem">${emptyMsg}</div>`;
  let html = `<div class="section-title">${title}</div><div class="parlays-grid">`;
  for (let i = 0; i < parlays.length; i++) html += renderParlay(parlays[i], i, sectionKey);
  html += `</div>`;
  return html;
}

function renderParlays(data) {
  let html = '';
  if (!data.total_legs) {
    document.getElementById('content').innerHTML =
      '<div class="empty-state">No upcoming matches with usable odds right now, so there is nothing to combine. Check back closer to match days.</div>';
    return;
  }

  // Stats
  html += `
    <div class="stats-bar">
      <div class="stat-card"><div class="label">Matches</div><div class="value blue">${esc(data.total_legs)}</div></div>
      <div class="stat-card"><div class="label">Combos</div><div class="value orange">${esc(data.stats.total_combos.toLocaleString())}</div></div>
      <div class="stat-card"><div class="label">Bankroll</div><div class="value">$${esc(data.bankroll)}</div></div>
      <div class="stat-card"><div class="label">Best EV (model estimate)</div><div class="value ${data.stats.best_ev >= 0 ? 'green' : 'yellow'}">${(data.stats.best_ev * 100).toFixed(1)}%</div></div>
    </div>
  `;

  // Three strategy sections
  html += renderSection(
    'Conservative &mdash; Highest Win Probability',
    data.conservative,
    'No conservative parlays found.',
    'conservative'
  );

  html += '<div style="margin-top:1.5rem"></div>';

  html += renderSection(
    'Balanced &mdash; Best Risk/Reward (Least Vig)',
    data.balanced,
    'No balanced parlays found.',
    'balanced'
  );

  html += '<div style="margin-top:1.5rem"></div>';

  html += renderSection(
    'Aggressive &mdash; Highest Payout Potential',
    data.aggressive,
    'No aggressive parlays found.',
    'aggressive'
  );

  // Top Overall
  if (data.top_parlays && data.top_parlays.length > 0) {
    html += '<div style="margin-top:1.5rem"></div>';
    html += renderSection('All Top Picks (Ranked)', data.top_parlays, '', 'top');
  }

  // Available Legs
  if (data.viable_legs && data.viable_legs.length > 0) {
    html += `
      <div style="margin-top:2rem">
        <div class="section-title">Available Legs (Ranked by Edge)</div>
        <div class="table-container">
          <div class="table-scroll">
            <table class="legs-table">
              <thead><tr>
                <th class="sticky-col">Pick</th>
                <th>vs</th>
                <th>League</th>
                <th>Model Prob</th>
                <th>Book Implied</th>
                <th>Book Odds</th>
                <th>Edge</th>
                <th>Model estimate</th>
              </tr></thead>
              <tbody>
    `;
    for (const leg of data.viable_legs) {
      const edgeClass = leg.edge > 0 ? 'green' : 'red';
      html += `<tr>
        <td class="sticky-col" style="font-weight:700">${esc(leg.pick)}</td>
        <td style="color:var(--text-muted)">${esc(leg.opponent)}</td>
        <td>${esc(leg.league)}</td>
        <td>${esc(leg.model_prob)}%</td>
        <td style="color:var(--text-muted)">${esc(leg.book_implied)}%</td>
        <td><strong>${esc(leg.book_odds)}</strong></td>
        <td class="${edgeClass}" style="font-weight:700">${leg.edge > 0 ? '+' : ''}${esc(leg.edge)}%</td>
        <td>${esc(leg.confidence)}%</td>
      </tr>`;
    }
    html += `</tbody></table></div></div></div>`;
  }

  document.getElementById('content').innerHTML = html;
}

async function loadParlays() {
  const bankroll = document.getElementById('bankrollInput').value || 120;
  const maxLegs = document.getElementById('maxLegsInput').value || 4;
  const content = document.getElementById('content');

  content.innerHTML = `<div class="loading-state"><div class="spinner"></div><div>Finding best parlays...</div></div>`;

  try {
    const data = await fetchJSON(`/api/parlays?bankroll=${encodeURIComponent(bankroll)}&max_legs=${encodeURIComponent(maxLegs)}`);
    if (!data.success) throw new Error(data.error || 'Failed');
    renderParlays(data);
    document.getElementById('offlineNotice').hidden = !data.offline;
  } catch (err) {
    content.innerHTML = `<div class="error-state" role="alert">Could not build parlays: ${esc(err.message)} <button type="button" class="go-btn">Try again</button></div>`;
    content.querySelector('.error-state button').addEventListener('click', () => loadParlays());
  }
}

loadParlays();

document.getElementById('findParlaysBtn').addEventListener('click', () => loadParlays());
