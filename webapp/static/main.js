const chartEl = document.getElementById("chart");
const statusEl = document.getElementById("chart-status");

const chart = LightweightCharts.createChart(chartEl, {
  layout: {
    background: { color: "transparent" },
    textColor: "#8891A3",
    fontFamily: "IBM Plex Mono, monospace",
    fontSize: 11,
  },
  grid: {
    vertLines: { color: "#1A2029" },
    horzLines: { color: "#1A2029" },
  },
  rightPriceScale: { borderColor: "#232A38" },
  timeScale: {
    borderColor: "#232A38",
    timeVisible: true,
    secondsVisible: false,
  },
  crosshair: { mode: LightweightCharts.CrosshairMode.Normal },
});

const candleSeries = chart.addCandlestickSeries({
  upColor: "#2FBF71",
  downColor: "#E5484D",
  borderVisible: false,
  wickUpColor: "#2FBF71",
  wickDownColor: "#E5484D",
});

window.addEventListener("resize", () => {
  chart.applyOptions({
    width: chartEl.clientWidth,
    height: chartEl.clientHeight,
  });
});

let currentTicker = null;
let currentMode = "backtest";
let currentTf = "1h";
let activePriceLines = [];

function clearPriceLines() {
  activePriceLines.forEach((pl) => candleSeries.removePriceLine(pl));
  activePriceLines = [];
}

function fmtPct(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "—";
  return (x >= 0 ? "+" : "") + (x * 100).toFixed(2) + "%";
}

function pctClass(x) {
  if (x === null || x === undefined) return "";
  return x >= 0 ? "pos" : "neg";
}

// ---------------- PH session strip ----------------

const SESSIONS = [
  { name: "ASIAN", start: 7, end: 10, color: "#2A3B4D" },
  { name: "LONDON", start: 15, end: 18, color: "#3F5568" },
  { name: "NY", start: 20, end: 23, color: "#4A6B47" },
];

function renderSessionStrip() {
  const track = document.getElementById("session-track");
  track.innerHTML = "";
  SESSIONS.forEach((s) => {
    const block = document.createElement("div");
    block.className = "session-block";
    block.style.left = (s.start / 24) * 100 + "%";
    block.style.width = ((s.end - s.start) / 24) * 100 + "%";
    block.style.background = s.color;
    block.textContent = s.name;
    track.appendChild(block);
  });

  const now = new Date();
  const phHour = ((now.getUTCHours() + 8) % 24) + now.getUTCMinutes() / 60;
  const nowMarker = document.createElement("div");
  nowMarker.className = "session-now";
  nowMarker.style.left = (phHour / 24) * 100 + "%";
  nowMarker.title = "Now (PH time)";
  track.appendChild(nowMarker);
}

// ---------------- Data loading ----------------

async function loadTickers() {
  const res = await fetch(`/api/tickers?tf=${currentTf}`);
  const tickers = await res.json();
  const select = document.getElementById("ticker-select");
  select.innerHTML = "";
  tickers.forEach((t) => {
    const opt = document.createElement("option");
    opt.value = t;
    opt.textContent = t;
    select.appendChild(opt);
  });
  if (tickers.length) {
    // Keep the current ticker selected if it exists in the new timeframe's
    // universe (e.g. EURUSD=X exists in both 1h and LTF); otherwise fall
    // back to the first ticker in the new list.
    currentTicker = tickers.includes(currentTicker)
      ? currentTicker
      : tickers[0];
    select.value = currentTicker;
  } else {
    currentTicker = null;
  }
}

async function loadChart() {
  if (!currentTicker) {
    candleSeries.setData([]);
    candleSeries.setMarkers([]);
    statusEl.textContent = `No pairs trained yet for ${currentTf === "ltf" ? "the LTF universe" : "this timeframe"}.`;
    return;
  }
  statusEl.textContent = `Loading ${currentTicker} (${currentMode}, ${currentTf})...`;
  clearPriceLines();
  candleSeries.setMarkers([]);

  document.getElementById("backtest-card").style.display =
    currentMode === "backtest" ? "block" : "none";
  document.getElementById("live-card").style.display =
    currentMode === "live" ? "block" : "none";

  try {
    const res = await fetch(
      `/api/${currentMode}/${encodeURIComponent(currentTicker)}?tf=${currentTf}`,
    );
    const data = await res.json();

    if (data.error) {
      statusEl.textContent = `⚠ ${data.error}`;
      candleSeries.setData([]);
      return;
    }

    candleSeries.setData(data.candles);
    chart.timeScale().fitContent();
    statusEl.textContent = "";

    if (currentMode === "backtest") {
      candleSeries.setMarkers(data.markers || []);
      updateModelCard(data);
      updateBacktestCard(data);
      updateTradesList(
        (data.markers || []).length ? backtestTradeSummaries(data) : [],
      );
    } else {
      updateLiveCard(data);
      updateTradesList(data.closed_trades || [], true);
    }
  } catch (e) {
    statusEl.textContent = `⚠ Failed to load: ${e}`;
  }
}

function backtestTradeSummaries(data) {
  // Rebuild simple trade rows from markers (pairs of IN/OUT) for the side list
  const rows = [];
  const markers = data.markers || [];
  for (let i = 0; i < markers.length - 1; i += 2) {
    const inM = markers[i],
      outM = markers[i + 1];
    if (!inM || !outM) continue;
    rows.push({ label: outM.text, win: outM.color === "#2FBF71" });
  }
  return rows;
}

function updateModelCard(data) {
  document.getElementById("m-auc").textContent =
    data.avg_fold_auc != null ? data.avg_fold_auc.toFixed(4) : "—";
  document.getElementById("m-f1").textContent =
    data.avg_fold_f1 != null ? data.avg_fold_f1.toFixed(4) : "—";
}

function updateBacktestCard(data) {
  const s = data.stats || {};
  const set = (id, text, cls) => {
    const el = document.getElementById(id);
    el.textContent = text;
    el.className = cls || "";
  };
  set("bt-return", fmtPct(s.total_return), pctClass(s.total_return));
  set("bt-bh", fmtPct(s.buy_hold_return), pctClass(s.buy_hold_return));
  set(
    "bt-excess",
    fmtPct(s.excess_vs_buy_hold),
    pctClass(s.excess_vs_buy_hold),
  );
  set("bt-dd", fmtPct(s.max_drawdown), "neg");
  set("bt-trades", s.n_trades != null ? s.n_trades : "—");
  set(
    "bt-winrate",
    s.win_rate != null ? (s.win_rate * 100).toFixed(1) + "%" : "—",
  );
}

function updateLiveCard(data) {
  const body = document.getElementById("live-position-body");
  const p = data.position;
  if (!p) {
    body.innerHTML = `<div class="empty-state">No open position for this pair right now.</div>`;
    return;
  }

  clearPriceLines();
  activePriceLines.push(
    candleSeries.createPriceLine({
      price: p.entry_price,
      color: "#C9A227",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Solid,
      axisLabelVisible: true,
      title: "entry",
    }),
  );
  activePriceLines.push(
    candleSeries.createPriceLine({
      price: p.stop_price,
      color: "#E5484D",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: "stop",
    }),
  );
  activePriceLines.push(
    candleSeries.createPriceLine({
      price: p.target_price,
      color: "#2FBF71",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      axisLabelVisible: true,
      title: "target",
    }),
  );

  const dirClass = p.direction === "LONG" ? "long" : "short";
  body.innerHTML = `
    <div class="direction-badge ${dirClass}">${p.direction}</div>
    <div class="position-detail-row"><span>Entry</span><span>${p.entry_price.toFixed(5)}</span></div>
    <div class="position-detail-row"><span>Stop</span><span>${p.stop_price.toFixed(5)}</span></div>
    <div class="position-detail-row"><span>Target</span><span>${p.target_price.toFixed(5)}</span></div>
    <div class="position-detail-row"><span>Size</span><span>${p.size_units.toFixed(4)}</span></div>
    <div class="position-detail-row"><span>Kelly</span><span>${(p.kelly_fraction * 100).toFixed(2)}%</span></div>
    <div class="position-detail-row"><span>Opened</span><span>${new Date(p.entry_time).toLocaleString()}</span></div>
  `;
}

function updateTradesList(trades, isLive) {
  const el = document.getElementById("trades-list");
  if (!trades || !trades.length) {
    el.innerHTML = `<div class="empty-state">No closed trades yet.</div>`;
    return;
  }
  el.innerHTML = "";
  trades
    .slice()
    .reverse()
    .forEach((t) => {
      const row = document.createElement("div");
      if (isLive) {
        const win = t.net_pnl > 0;
        row.className = `trade-item ${win ? "win" : "loss"}`;
        row.innerHTML = `<span>${t.direction} ${t.reason}</span><span>${fmtPct(t.net_return_pct)}</span>`;
      } else {
        row.className = `trade-item ${t.win ? "win" : "loss"}`;
        row.innerHTML = `<span>trade</span><span>${t.label}</span>`;
      }
      el.appendChild(row);
    });
}

// ---------------- Event wiring ----------------

document.getElementById("ticker-select").addEventListener("change", (e) => {
  currentTicker = e.target.value;
  loadChart();
});

document.getElementById("tf-toggle").addEventListener("click", async (e) => {
  const btn = e.target.closest(".mode-btn");
  if (!btn) return;
  document
    .querySelectorAll("#tf-toggle .mode-btn")
    .forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  currentTf = btn.dataset.tf;
  await loadTickers();
  await loadChart();
});

document.getElementById("mode-toggle").addEventListener("click", (e) => {
  const btn = e.target.closest(".mode-btn");
  if (!btn) return;
  document
    .querySelectorAll("#mode-toggle .mode-btn")
    .forEach((b) => b.classList.remove("active"));
  btn.classList.add("active");
  currentMode = btn.dataset.mode;
  loadChart();
});

// ---------------- Init ----------------

(async function init() {
  renderSessionStrip();
  setInterval(renderSessionStrip, 60000);
  chart.applyOptions({
    width: chartEl.clientWidth,
    height: chartEl.clientHeight,
  });
  await loadTickers();
  await loadChart();
})();
