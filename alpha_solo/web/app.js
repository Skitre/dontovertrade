/* ==========================================================================
   AlphaTrader-Solo | Warm AI Workspace Client (Claude + Notion Aesthetic)
   - Real-Time 2s Binance Candle & Quote Streaming (LIVE_TICK + Price Flash)
   - 3-Step Onboarding Guide + Hands-Free Auto-Pilot (25s Countdown)
   - One-Click Quick-Note Chips + Collapsible Sandbox Drawer
   ========================================================================== */

(function () {
  "use strict";

  const THEME_STORAGE_KEY = "alpha_solo_workspace_theme";
  const GUIDE_COLLAPSED_KEY = "alpha_solo_guide_collapsed";
  const AUTOPILOT_INTERVAL_SEC = 25;

  const state = {
    dashboard: null,
    symbol: "BTCUSDT",
    interval: "5m",
    activeTab: "positions",
    klinesBundle: null,
    visibleBarsCount: 76,
    hoverBarIndex: null,
    sse: null,
    busy: false,
    activeTurnCardByRound: {},
    lastMarkBySymbol: {},
    lastLiveTickMs: null,
    autoPilotEnabled: false,
    autoPilotMode: "bar_close",
    autoPilotRemainingSec: AUTOPILOT_INTERVAL_SEC,
    autoPilotTimerId: null,
    lastAutoWakeMs: 0,
    lastWall5mBucket: Math.floor(Date.now() / 300000),
    expandedDecisionRounds: new Set(),
    lastAutoOpenedRound: null,
  };

  const WAKE_KIND_LABELS = {
    MANUAL_WAKE: "手动看盘",
    AUTO_PILOT_WAKE: "自动盯盘巡检",
    SCHEDULED: "定时巡检",
    SIM_STEP_WAKE: "沙盒快进唤醒",
    EVENT_AUTO_WAKE: "盘面触发唤醒",
  };

  // ---------------------------------------------------------------------------
  // Formatting Helpers
  // ---------------------------------------------------------------------------

  function fmtUsd(val, signed = false) {
    const num = Number(val || 0);
    const absStr = Math.abs(num).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
    if (signed) {
      return (num >= 0 ? "+$" : "-$") + absStr;
    }
    return (num < 0 ? "-$" : "$") + absStr;
  }

  function fmtPrice(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const n = Number(val);
    if (Math.abs(n) >= 1000) {
      return n.toLocaleString("en-US", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
    }
    if (Math.abs(n) >= 1) return n.toFixed(3);
    return n.toFixed(5);
  }

  function fmtPct(val, signed = true) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "--";
    const n = Number(val);
    const prefix = signed && n > 0 ? "+" : "";
    return prefix + n.toFixed(2) + "%";
  }

  function fmtTime(tsMs) {
    if (!tsMs) return "--:--";
    const d = new Date(Number(tsMs));
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    const ss = String(d.getSeconds()).padStart(2, "0");
    return `${hh}:${mm}:${ss}`;
  }

  function fmtShortBarTime(tsMs) {
    const d = new Date(Number(tsMs));
    const mo = String(d.getMonth() + 1).padStart(2, "0");
    const da = String(d.getDate()).padStart(2, "0");
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    return `${mo}-${da} ${hh}:${mm}`;
  }

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatReasoningHtml(rawText) {
    if (!rawText || !String(rawText).trim()) {
      return `<div class="reply-segment">已完成本轮账户与盘面风控核验。</div>`;
    }
    const lines = String(rawText)
      .split(/\n+/)
      .map((l) => l.trim())
      .filter(Boolean);

    return lines
      .map((line) => {
        let safe = escHtml(line);
        safe = safe.replace(/^\[([A-Z0-9]{2,12}USDT)\]\s*/, '<span class="sym-inline-pill">$1</span>');
        safe = safe.replace(/#(\d+)\b/g, '<span class="exp-cite-pill">#$1</span>');
        return `<div class="reply-segment">${safe}</div>`;
      })
      .join("");
  }

  let toastTimer = null;
  function showToast(msg, isError = false) {
    const bar = document.getElementById("toast-bar");
    if (!bar) return;
    bar.textContent = msg;
    bar.classList.remove("hidden", "error");
    if (isError) bar.classList.add("error");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      bar.classList.add("hidden");
    }, 4500);
  }

  // ---------------------------------------------------------------------------
  // REST API Helper
  // ---------------------------------------------------------------------------

  async function apiFetch(url, options = {}) {
    const opts = Object.assign({ headers: {} }, options);
    if (opts.body && typeof opts.body === "object") {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(opts.body);
    }
    const resp = await fetch(url, opts);
    const data = await resp.json();
    if (!resp.ok || data.ok === false) {
      throw new Error(data.error || `HTTP ${resp.status}`);
    }
    return data;
  }

  // ---------------------------------------------------------------------------
  // Theme & 3-Step Guide Persistence
  // ---------------------------------------------------------------------------

  function syncThemeButtonLabel(theme) {
    const btn = document.getElementById("btn-theme-toggle");
    if (!btn) return;
    btn.textContent = theme === "dark" ? "☀ 切换暖白" : "☾ 切换深咖";
  }

  function initThemeAndGuide() {
    const savedTheme = localStorage.getItem(THEME_STORAGE_KEY) || "light";
    document.documentElement.setAttribute("data-theme", savedTheme);
    syncThemeButtonLabel(savedTheme);

    const themeBtn = document.getElementById("btn-theme-toggle");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme") || "light";
        const next = cur === "light" ? "dark" : "light";
        document.documentElement.setAttribute("data-theme", next);
        localStorage.setItem(THEME_STORAGE_KEY, next);
        syncThemeButtonLabel(next);
        drawCandlestickChart();
      });
    }

    const guideSteps = document.getElementById("onboarding-steps");
    const guideBtn = document.getElementById("btn-toggle-guide");
    const initCollapsed = localStorage.getItem(GUIDE_COLLAPSED_KEY) === "1";
    if (guideSteps && guideBtn) {
      guideSteps.classList.toggle("hidden", initCollapsed);
      guideBtn.textContent = initCollapsed ? "展开指南" : "收起指南";
      guideBtn.addEventListener("click", () => {
        const nowHidden = guideSteps.classList.toggle("hidden");
        localStorage.setItem(GUIDE_COLLAPSED_KEY, nowHidden ? "1" : "0");
        guideBtn.textContent = nowHidden ? "展开指南" : "收起指南";
      });
    }
  }

  // ---------------------------------------------------------------------------
  // Auto-Pilot Hands-Free Loop (Smart 5m Bar-Close + Watch vs 25s Fast Demo)
  // ---------------------------------------------------------------------------

  function secondsUntilNext5mClose() {
    const periodMs = 300000;
    const remMs = periodMs - (Date.now() % periodMs);
    return Math.max(1, Math.ceil(remMs / 1000));
  }

  function fmtMinSec(totalSec) {
    const s = Math.max(0, Math.floor(totalSec));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function secondsUntilNextFastWake() {
    const baseMs = state.lastAutoWakeMs || Date.now();
    const elapsedSec = Math.floor((Date.now() - baseMs) / 1000);
    return Math.max(1, AUTOPILOT_INTERVAL_SEC - Math.max(0, elapsedSec));
  }

  function updateAutoPilotButtonUI() {
    const btn = document.getElementById("btn-autopilot");
    const rhythmSel = document.getElementById("autopilot-rhythm");
    if (rhythmSel && document.activeElement !== rhythmSel) {
      rhythmSel.value = state.autoPilotMode || "bar_close";
    }
    if (!btn) return;
    const isThinking = Boolean(state.busy || (state.dashboard && state.dashboard.wake_in_progress));
    if (!state.autoPilotEnabled) {
      btn.classList.remove("running");
      btn.textContent = isThinking ? "✦ 看盘思考中…" : "▶ 开启自动盯盘";
    } else {
      btn.classList.add("running");
      if (isThinking) {
        btn.textContent = "⏸ 自动盯盘思考中…";
      } else if (state.autoPilotMode === "bar_close") {
        btn.textContent = `⏸ 收线盯盘 (${fmtMinSec(secondsUntilNext5mClose())})`;
      } else {
        btn.textContent = `⏸ 快巡中 (${secondsUntilNextFastWake()}s)`;
      }
    }
  }

  function initAutoPilotUITicker() {
    if (state.autoPilotTimerId) clearInterval(state.autoPilotTimerId);
    state.autoPilotTimerId = setInterval(() => {
      if (state.autoPilotEnabled) {
        updateAutoPilotButtonUI();
      }
    }, 1000);
  }

  async function runSingleWake(wakeKind = "MANUAL_WAKE") {
    if (state.busy) return;
    setBusy(true);
    state.lastAutoWakeMs = Date.now();
    updateAutoPilotButtonUI();
    try {
      const res = await apiFetch("/api/trader/wake", {
        method: "POST",
        body: { wake_kind: wakeKind },
      });
      applyDashboardState(res.state);
      if (res.outcome) {
        populateTurnConclusion(
          res.outcome.round_no,
          {
            verification: res.outcome.verification,
            actions_count: (res.outcome.actions || []).length,
            equity_after: res.outcome.account_after && res.outcome.account_after.equity,
          },
          res.outcome.final_text
        );
      }
    } catch (err) {
      showToast(`唤醒提示：${err.message}`, true);
    } finally {
      setBusy(false);
      state.lastAutoWakeMs = Date.now();
      updateAutoPilotButtonUI();
    }
  }

  async function toggleAutoPilot() {
    const nextEnabled = !state.autoPilotEnabled;
    try {
      const res = await apiFetch("/api/config", {
        method: "POST",
        body: {
          autopilot_enabled: nextEnabled,
          autopilot_mode: state.autoPilotMode || "bar_close",
        },
      });
      applyDashboardState(res.state);
      if (nextEnabled) {
        showToast(
          state.autoPilotMode === "bar_close"
            ? "已开启后台驻留「5m 收线 + 预警触发」盯盘：刷新页面也不会中断"
            : "已开启后台驻留「25s 演示快巡」盯盘：刷新页面也不会中断"
        );
      } else {
        showToast("已暂停自动盯盘，您仍可随时点击「✦ 立即看一次盘」");
      }
    } catch (err) {
      showToast(`切换盯盘状态失败：${err.message}`, true);
    }
  }

  // ---------------------------------------------------------------------------
  // State Fetching & Live Market Mode UI
  // ---------------------------------------------------------------------------

  async function refreshAll() {
    const [dash, klines] = await Promise.all([
      apiFetch("/api/state"),
      apiFetch(
        `/api/klines?symbol=${encodeURIComponent(state.symbol)}&interval=${encodeURIComponent(state.interval)}&limit=120`
      ),
    ]);
    state.dashboard = dash;
    state.klinesBundle = klines;
    renderAll();
  }

  async function refreshKlinesOnly() {
    const klines = await apiFetch(
      `/api/klines?symbol=${encodeURIComponent(state.symbol)}&interval=${encodeURIComponent(state.interval)}&limit=120`
    );
    state.klinesBundle = klines;
    renderQuoteStrip();
    drawCandlestickChart();
  }

  function applyDashboardState(dash) {
    if (!dash) return;
    state.dashboard = dash;
    const wl = (dash.risk_config && dash.risk_config.symbol_whitelist) || ["BTCUSDT", "ETHUSDT", "SOLUSDT"];
    if (!wl.includes(state.symbol) && wl.length > 0) {
      state.symbol = wl[0];
    }
    renderAll();
    refreshKlinesOnly().catch(() => {});
  }

  function renderMarketModeStatus() {
    if (!state.dashboard) return;
    const pill = document.getElementById("market-mode-pill");
    const txt = document.getElementById("market-mode-text");
    const backBtn = document.getElementById("btn-back-to-live");
    if (!pill || !txt || !backBtn) return;

    const isLive = state.dashboard.market_mode === "LIVE";
    const isOfflineServer = state.dashboard.config && state.dashboard.config.offline;

    if (isLive && !isOfflineServer) {
      pill.className = "feed-status-pill live";
      const timeStr = state.lastLiveTickMs ? fmtTime(state.lastLiveTickMs) : fmtTime(Date.now());
      txt.textContent = `币安实盘实时跳动中 · ${timeStr}`;
      backBtn.classList.add("hidden");
    } else {
      pill.className = "feed-status-pill sandbox";
      txt.textContent = isOfflineServer ? "离线合成行情模式" : "🧪 沙盒快进演练模式";
      backBtn.classList.toggle("hidden", Boolean(isOfflineServer));
    }
  }

  // ---------------------------------------------------------------------------
  // Top Strip & Market Strip Rendering
  // ---------------------------------------------------------------------------

  function renderAll() {
    if (!state.dashboard) return;
    renderTopStrip();
    renderMarketModeStatus();
    renderSymbolTabs();
    renderQuoteStrip();
    drawCandlestickChart();
    renderLedgerTabs();
    renderSettingsAndNote();
    renderDecisionAccordion();
  }

  function renderTopStrip() {
    const acct = state.dashboard.account || {};
    const eqEl = document.getElementById("m-equity");
    const retEl = document.getElementById("m-return");
    const upnlEl = document.getElementById("m-upnl");
    const availEl = document.getElementById("m-avail");
    const ddEl = document.getElementById("m-dd");
    const hBadge = document.getElementById("btn-harness-badge");

    eqEl.textContent = fmtUsd(acct.equity, false);

    const retPct = Number(acct.return_pct || 0);
    retEl.textContent = fmtPct(retPct, true);
    retEl.className = "metric-value " + (retPct > 0 ? "up" : retPct < 0 ? "down" : "");

    const upnl = Number(acct.unrealized_pnl || 0);
    upnlEl.textContent = fmtUsd(upnl, true);
    upnlEl.className = "metric-value " + (upnl > 0 ? "up" : upnl < 0 ? "down" : "");

    availEl.textContent = fmtUsd(acct.available_margin, false);

    const dd = Number(acct.drawdown_from_peak_pct || 0);
    ddEl.textContent = dd.toFixed(2) + "%";
    ddEl.className = "metric-value " + (dd > 0 ? "down" : "");

    const hOn = Boolean(state.dashboard.harness_enabled);
    hBadge.textContent = hOn ? "🛡️ 技能门禁 · 已开启" : "⚪ 技能门禁 · 已关闭";
    hBadge.className = "pill-toggle " + (hOn ? "harness-on" : "harness-off");
  }

  function renderSymbolTabs() {
    const wl = (state.dashboard.risk_config && state.dashboard.risk_config.symbol_whitelist) || [
      "BTCUSDT",
      "ETHUSDT",
      "SOLUSDT",
    ];
    const container = document.getElementById("symbol-tabs");
    container.innerHTML = wl
      .map(
        (sym) =>
          `<button class="seg-btn ${sym === state.symbol ? "active" : ""}" data-symbol="${escHtml(sym)}">${escHtml(sym)}</button>`
      )
      .join("");
    container.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.symbol = btn.getAttribute("data-symbol");
        state.hoverBarIndex = null;
        renderSymbolTabs();
        refreshKlinesOnly().catch((e) => showToast(e.message, true));
      });
    });
  }

  let priceFlashTimer = null;
  function flashQuotePrice(direction) {
    const markCell = document.getElementById("q-mark") && document.getElementById("q-mark").parentElement;
    const lastCell = document.getElementById("q-last") && document.getElementById("q-last").parentElement;
    if (!markCell || !lastCell) return;

    const cls = direction > 0 ? "flash-up" : "flash-down";
    markCell.classList.remove("flash-up", "flash-down");
    lastCell.classList.remove("flash-up", "flash-down");
    markCell.classList.add(cls);
    lastCell.classList.add(cls);

    if (priceFlashTimer) clearTimeout(priceFlashTimer);
    priceFlashTimer = setTimeout(() => {
      markCell.classList.remove("flash-up", "flash-down");
      lastCell.classList.remove("flash-up", "flash-down");
    }, 360);
  }

  function renderQuoteStrip() {
    const kb = state.klinesBundle;
    const snap =
      (kb && kb.snapshot) ||
      (state.dashboard && state.dashboard.quotes && state.dashboard.quotes[state.symbol]) ||
      {};
    const ind = (kb && kb.indicators) || {};

    const curMark = Number(snap.mark_price || 0);
    const prevMark = state.lastMarkBySymbol[state.symbol];
    if (prevMark !== undefined && curMark > 0 && Math.abs(curMark - prevMark) > 1e-8) {
      flashQuotePrice(curMark > prevMark ? 1 : -1);
    }
    if (curMark > 0) {
      state.lastMarkBySymbol[state.symbol] = curMark;
    }

    document.getElementById("q-mark").textContent = fmtPrice(snap.mark_price);
    document.getElementById("q-last").textContent = fmtPrice(snap.last_price);

    const chgEl = document.getElementById("q-chg24");
    const chg24 = Number(snap.change_24h_pct || 0);
    chgEl.textContent = fmtPct(chg24, true);
    chgEl.className = "q-val " + (chg24 > 0 ? "up" : chg24 < 0 ? "down" : "");

    const fRate = Number(snap.funding_rate || 0) * 100;
    document.getElementById("q-funding").textContent = fRate.toFixed(4) + "%";

    const rsi = ind.rsi14 ?? snap.rsi14;
    document.getElementById("q-rsi").textContent =
      rsi !== undefined && rsi !== null ? Number(rsi).toFixed(1) : "--";

    const atr = ind.atr14 ?? snap.atr14;
    document.getElementById("q-atr").textContent =
      atr !== undefined && atr !== null ? fmtPrice(atr) : "--";

    const e9 = ind.ema9 ?? snap.ema9;
    const e21 = ind.ema21 ?? snap.ema21;
    document.getElementById("q-ema").textContent =
      e9 && e21 ? `${fmtPrice(e9)} / ${fmtPrice(e21)}` : "--";
  }

  // ---------------------------------------------------------------------------
  // Soft, Low-Pressure Candlestick Chart (<canvas>)
  // ---------------------------------------------------------------------------

  function computeEmaArray(closes, period) {
    if (!closes.length) return [];
    const k = 2 / (period + 1);
    const out = [closes[0]];
    for (let i = 1; i < closes.length; i++) {
      out.push(closes[i] * k + out[i - 1] * (1 - k));
    }
    return out;
  }

  function fillRoundRect(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w / 2, h / 2);
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + w, y, x + w, y + h, radius);
    ctx.arcTo(x + w, y + h, x, y + h, radius);
    ctx.arcTo(x, y + h, x, y, radius);
    ctx.arcTo(x, y, x + w, y, radius);
    ctx.closePath();
    ctx.fill();
  }

  function drawCandlestickChart() {
    const canvas = document.getElementById("kline-canvas");
    const stage = document.getElementById("chart-stage");
    if (!canvas || !stage || !state.klinesBundle) return;

    const allBars = state.klinesBundle.bars || [];
    if (!allBars.length) return;

    const rect = stage.getBoundingClientRect();
    const cssW = Math.max(320, Math.floor(rect.width));
    const cssH = Math.max(190, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;

    if (canvas.width !== Math.floor(cssW * dpr) || canvas.height !== Math.floor(cssH * dpr)) {
      canvas.width = Math.floor(cssW * dpr);
      canvas.height = Math.floor(cssH * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    const cs = getComputedStyle(document.documentElement);
    const bgChart = cs.getPropertyValue("--bg-chart").trim() || "#FDFCF9";
    const gridCol = cs.getPropertyValue("--chart-grid").trim() || "#F0EDE6";
    const axisCol = cs.getPropertyValue("--chart-axis").trim() || "#8E8A80";
    const textMain = cs.getPropertyValue("--text-main").trim() || "#26251E";
    const upCol = cs.getPropertyValue("--chart-up").trim() || "#348F68";
    const downCol = cs.getPropertyValue("--chart-down").trim() || "#D15B53";
    const volUpCol = cs.getPropertyValue("--chart-vol-up").trim() || "rgba(52, 143, 104, 0.16)";
    const volDownCol = cs.getPropertyValue("--chart-vol-down").trim() || "rgba(209, 91, 83, 0.16)";
    const ema9Col = cs.getPropertyValue("--chart-ema9").trim() || "#D97757";
    const ema21Col = cs.getPropertyValue("--chart-ema21").trim() || "#5B7CFA";
    const watchCol = cs.getPropertyValue("--skill").trim() || "#B87A28";

    ctx.fillStyle = bgChart;
    ctx.fillRect(0, 0, cssW, cssH);

    const allCloses = allBars.map((b) => Number(b.close));
    const ema9Full = computeEmaArray(allCloses, 9);
    const ema21Full = computeEmaArray(allCloses, 21);

    const count = Math.min(allBars.length, Math.max(20, state.visibleBarsCount));
    const startIdx = allBars.length - count;
    const bars = allBars.slice(startIdx);
    const ema9 = ema9Full.slice(startIdx);
    const ema21 = ema21Full.slice(startIdx);

    const padTop = 34;
    const padBottom = 26;
    const padLeft = 12;
    const padRight = 96;
    const plotW = cssW - padLeft - padRight;
    const plotH = cssH - padTop - padBottom;

    let minP = Infinity;
    let maxP = -Infinity;
    let maxVol = 1;

    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      if (b.low < minP) minP = Number(b.low);
      if (b.high > maxP) maxP = Number(b.high);
      if (b.volume > maxVol) maxVol = Number(b.volume);
    }

    const kb = state.klinesBundle;
    const overlayPrices = [];
    if (kb.entry_price) overlayPrices.push(Number(kb.entry_price));
    if (kb.stop_loss_price) overlayPrices.push(Number(kb.stop_loss_price));
    (kb.take_profits || []).forEach((tp) => {
      if (tp && tp.price) overlayPrices.push(Number(tp.price));
    });
    const watches = (kb.price_lines && kb.price_lines.watches) || [];
    watches.forEach((w) => {
      if (w && w.level) overlayPrices.push(Number(w.level));
    });

    const barMid = (minP + maxP) / 2;
    overlayPrices.forEach((p) => {
      if (Math.abs(p - barMid) / Math.max(1e-9, barMid) < 0.08) {
        if (p < minP) minP = p;
        if (p > maxP) maxP = p;
      }
    });

    const span = Math.max(1e-6, maxP - minP);
    minP -= span * 0.08;
    maxP += span * 0.08;

    const priceToY = (p) => padTop + ((maxP - p) / (maxP - minP)) * plotH;
    const stepX = plotW / bars.length;
    const idxToX = (i) => padLeft + (i + 0.5) * stepX;

    // 1. Subtle Grid Lines & Right Price Scale
    ctx.strokeStyle = gridCol;
    ctx.lineWidth = 1;
    ctx.font = '500 10.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
    ctx.fillStyle = axisCol;

    const gridRows = 5;
    for (let r = 0; r <= gridRows; r++) {
      const y = Math.round(padTop + (plotH * r) / gridRows) + 0.5;
      const pVal = maxP - ((maxP - minP) * r) / gridRows;
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(cssW - padRight, y);
      ctx.stroke();
      ctx.fillText(fmtPrice(pVal), cssW - padRight + 8, y + 3.5);
    }

    ctx.beginPath();
    ctx.moveTo(cssW - padRight + 0.5, 0);
    ctx.lineTo(cssW - padRight + 0.5, cssH);
    ctx.stroke();

    const timeTicks = 5;
    for (let t = 0; t <= timeTicks; t++) {
      const bi = Math.min(bars.length - 1, Math.floor(((bars.length - 1) * t) / timeTicks));
      const x = Math.round(idxToX(bi)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(x, padTop);
      ctx.lineTo(x, cssH - padBottom);
      ctx.stroke();
      ctx.fillStyle = axisCol;
      const lbl = fmtShortBarTime(bars[bi].open_time);
      ctx.fillText(lbl, Math.max(6, Math.min(cssW - padRight - 68, x - 30)), cssH - 8);
    }

    // 2. Soft Pastel Volume Bars
    const volMaxH = plotH * 0.15;
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const isUp = Number(b.close) >= Number(b.open);
      const vh = Math.max(1.5, (Number(b.volume || 0) / maxVol) * volMaxH);
      const x = idxToX(i);
      const bw = Math.max(2, stepX * 0.56);
      ctx.fillStyle = isUp ? volUpCol : volDownCol;
      fillRoundRect(ctx, x - bw / 2, padTop + plotH - vh, bw, vh, 2);
    }

    // 3. Muted Sage & Coral Candlesticks
    const candleW = Math.max(2.5, Math.min(13, stepX * 0.64));
    for (let i = 0; i < bars.length; i++) {
      const b = bars[i];
      const o = Number(b.open);
      const h = Number(b.high);
      const l = Number(b.low);
      const c = Number(b.close);
      const isUp = c >= o;
      const col = isUp ? upCol : downCol;

      const x = Math.round(idxToX(i)) + 0.5;
      const yHigh = priceToY(h);
      const yLow = priceToY(l);
      const yOpen = priceToY(o);
      const yClose = priceToY(c);

      ctx.strokeStyle = col;
      ctx.lineWidth = 1.15;
      ctx.beginPath();
      ctx.moveTo(x, yHigh);
      ctx.lineTo(x, yLow);
      ctx.stroke();

      const topY = Math.min(yOpen, yClose);
      const bodyH = Math.max(1.8, Math.abs(yClose - yOpen));
      ctx.fillStyle = col;
      fillRoundRect(ctx, x - candleW / 2, topY, candleW, bodyH, 1.5);
    }

    // 4. Smooth EMA9 & EMA21 Curves
    function drawSmoothLine(arr, color, width) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.lineJoin = "round";
      ctx.lineCap = "round";
      ctx.beginPath();
      for (let i = 0; i < arr.length; i++) {
        const x = idxToX(i);
        const y = priceToY(arr[i]);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
      ctx.restore();
    }
    drawSmoothLine(ema21, ema21Col, 1.45);
    drawSmoothLine(ema9, ema9Col, 1.65);

    // 5. Rounded Price Pill Overlays
    function drawPricePillLine(price, prefix, pillBg, pillFg = "#FFFFFF", dashed = true) {
      if (!price || price < minP || price > maxP) return;
      const y = Math.round(priceToY(price)) + 0.5;
      ctx.save();
      ctx.strokeStyle = pillBg;
      ctx.lineWidth = 1.15;
      if (dashed) ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padLeft, y);
      ctx.lineTo(cssW - padRight, y);
      ctx.stroke();
      ctx.setLineDash([]);

      const pillX = cssW - padRight + 4;
      const pillW = padRight - 8;
      const pillH = 18;
      ctx.fillStyle = pillBg;
      fillRoundRect(ctx, pillX, y - pillH / 2, pillW, pillH, 6);

      ctx.fillStyle = pillFg;
      ctx.font = '600 9.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      const labelText = prefix ? `${prefix} ${fmtPrice(price)}` : fmtPrice(price);
      ctx.fillText(labelText, pillX + 5, y + 3.2);
      ctx.restore();
    }

    const liveMark = kb.snapshot && kb.snapshot.mark_price;
    if (liveMark) {
      const lastBar = bars[bars.length - 1];
      const livePillCol = lastBar && Number(lastBar.close) >= Number(lastBar.open) ? upCol : downCol;
      drawPricePillLine(Number(liveMark), "", livePillCol, "#FFFFFF", true);
    }
    if (kb.entry_price) {
      drawPricePillLine(Number(kb.entry_price), "EN", "#4B6B88", "#FFFFFF", false);
    }
    if (kb.stop_loss_price) {
      drawPricePillLine(Number(kb.stop_loss_price), "SL", downCol, "#FFFFFF", true);
    }
    (kb.take_profits || []).forEach((tp, idx) => {
      if (tp && tp.price) {
        drawPricePillLine(Number(tp.price), `T${idx + 1}`, upCol, "#FFFFFF", true);
      }
    });
    watches.forEach((w) => {
      if (w && w.level) {
        drawPricePillLine(Number(w.level), "W", watchCol, "#FFFFFF", true);
      }
    });

    // 6. Soft Rounded B / S Trade Markers
    const markers = kb.fill_markers || [];
    markers.forEach((m) => {
      const mTs = Number(m.ts_ms || 0);
      let bestIdx = -1;
      for (let i = 0; i < bars.length; i++) {
        if (mTs >= Number(bars[i].open_time) && mTs <= Number(bars[i].close_time) + 1000) {
          bestIdx = i;
          break;
        }
      }
      if (bestIdx < 0 && bars.length > 0 && mTs >= Number(bars[bars.length - 1].open_time)) {
        bestIdx = bars.length - 1;
      }
      if (bestIdx < 0) return;

      const b = bars[bestIdx];
      const isBuy = m.side === "B";
      const x = idxToX(bestIdx);
      const y = isBuy ? priceToY(Number(b.low)) + 14 : priceToY(Number(b.high)) - 14;

      ctx.fillStyle = isBuy ? upCol : downCol;
      fillRoundRect(ctx, x - 8, y - 8, 16, 16, 5);
      ctx.fillStyle = "#FFFFFF";
      ctx.font = '700 9.5px -apple-system, BlinkMacSystemFont, "Inter", sans-serif';
      ctx.fillText(isBuy ? "B" : "S", x - 3.3, y + 3.3);
    });

    // 7. Gentle Crosshair & HUD Readout
    const hudInfo = document.getElementById("chart-crosshair-info");
    if (state.hoverBarIndex !== null && state.hoverBarIndex >= 0 && state.hoverBarIndex < bars.length) {
      const hi = state.hoverBarIndex;
      const hb = bars[hi];
      const hx = Math.round(idxToX(hi)) + 0.5;
      const hy = Math.round(priceToY(Number(hb.close))) + 0.5;

      ctx.save();
      ctx.strokeStyle = textMain;
      ctx.globalAlpha = 0.22;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(hx, padTop);
      ctx.lineTo(hx, cssH - padBottom);
      ctx.moveTo(padLeft, hy);
      ctx.lineTo(cssW - padRight, hy);
      ctx.stroke();
      ctx.restore();

      if (hudInfo) {
        hudInfo.textContent = `${fmtShortBarTime(hb.open_time)} · 开 ${fmtPrice(hb.open)}  高 ${fmtPrice(hb.high)}  低 ${fmtPrice(hb.low)}  收 ${fmtPrice(hb.close)}  量 ${Number(hb.volume).toFixed(1)}`;
      }
    } else if (bars.length > 0 && hudInfo) {
      const lb = bars[bars.length - 1];
      hudInfo.textContent = `${state.symbol} (${state.interval}) · 开 ${fmtPrice(lb.open)}  高 ${fmtPrice(lb.high)}  低 ${fmtPrice(lb.low)}  收 ${fmtPrice(lb.close)}`;
    }

    ctx.restore();
  }

  function bindChartInteractions() {
    const canvas = document.getElementById("kline-canvas");
    if (!canvas) return;

    canvas.addEventListener("mousemove", (ev) => {
      if (!state.klinesBundle || !state.klinesBundle.bars || !state.klinesBundle.bars.length) return;
      const rect = canvas.getBoundingClientRect();
      const padLeft = 12;
      const padRight = 96;
      const plotW = rect.width - padLeft - padRight;
      const mx = ev.clientX - rect.left - padLeft;
      const count = Math.min(state.klinesBundle.bars.length, Math.max(20, state.visibleBarsCount));
      const idx = Math.floor((mx / Math.max(1, plotW)) * count);
      state.hoverBarIndex = idx >= 0 && idx < count ? idx : null;
      drawCandlestickChart();
    });

    canvas.addEventListener("mouseleave", () => {
      state.hoverBarIndex = null;
      drawCandlestickChart();
    });

    canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const delta = ev.deltaY > 0 ? 10 : -10;
        state.visibleBarsCount = Math.max(24, Math.min(120, state.visibleBarsCount + delta));
        drawCandlestickChart();
      },
      { passive: false }
    );

    window.addEventListener("resize", () => drawCandlestickChart());
  }

  // ---------------------------------------------------------------------------
  // Bottom 4 Ledger Tabs Rendering
  // ---------------------------------------------------------------------------

  function renderLedgerTabs() {
    const dash = state.dashboard;
    const acct = dash.account || {};
    const positions = acct.positions || [];
    const orders = acct.open_orders || [];
    const watches = acct.active_watches || [];
    const closed = dash.closed_positions || [];
    const experiences = dash.experiences || [];

    document.getElementById("cnt-positions").textContent = String(positions.length);
    document.getElementById("cnt-orders").textContent = String(orders.length + watches.length);
    document.getElementById("cnt-closed").textContent = String(closed.length);
    document.getElementById("cnt-exp").textContent = String(experiences.filter((e) => e.active).length);

    renderPositionsPane(positions);
    renderOrdersAndWatchesPane(orders, watches);
    renderClosedReplayPane(closed);
    renderExperiencesPane(experiences, dash.experience_memory || "");
  }

  function renderPositionsPane(positions) {
    const el = document.getElementById("tab-positions");
    if (!positions.length) {
      el.innerHTML = `<div class="empty-state-card">当前空仓，暂无在途持仓。点击右侧 <strong>▶ 开启自动盯盘</strong> 或 <strong>✦ 立即看一次盘</strong>，AI 将在结构共振时自动模拟带保护止损的建仓。</div>`;
      return;
    }

    const rows = positions
      .map((p) => {
        const isLong = p.side === "LONG";
        const upnl = Number(p.unrealized_pnl || 0);
        const ur = Number(p.unrealized_r || 0);
        const pnlClass = upnl >= 0 ? "up" : "down";
        const rSign = ur >= 0 ? "+" : "";
        const tps =
          (p.take_profits || []).map((t) => `${fmtPrice(t.price)} (${t.percent}%)`).join(" / ") ||
          "未设";
        return `
          <tr>
            <td><strong>${escHtml(p.symbol)}</strong> <span class="mono-id">#${p.position_id}</span></td>
            <td><span class="side-pill ${isLong ? "long" : "short"}">${isLong ? "做多" : "做空"} ${p.leverage}x</span></td>
            <td>${fmtPrice(p.entry_price)}</td>
            <td>${fmtPrice(p.mark_price)}</td>
            <td class="down">${fmtPrice(p.stop_loss_price)} <span class="soft-tag">${Number(p.stop_distance_pct || 0).toFixed(2)}%</span></td>
            <td class="${pnlClass}" style="white-space:nowrap;"><strong>${fmtUsd(upnl, true)}</strong> (${rSign}${ur.toFixed(2)}R)</td>
            <td class="inv-text">
              <div style="margin-bottom:2px;"><span class="soft-tag warm">${escHtml(p.play_type || "PLAN")}</span> 止盈：${escHtml(tps)}</div>
              <div>失效条件：${escHtml(p.invalidation_condition || "--")}</div>
            </td>
            <td>
              <button class="table-action-btn close-btn js-close-pos" data-pid="${p.position_id}">平仓</button>
            </td>
          </tr>
        `;
      })
      .join("");

    el.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>标的</th>
            <th>方向与杠杆</th>
            <th>入场均价</th>
            <th>当前标记价</th>
            <th>保护止损</th>
            <th>未实现盈亏 ($ / R)</th>
            <th>剧本承诺与失效条件</th>
            <th>操作</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    el.querySelectorAll(".js-close-pos").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = Number(btn.getAttribute("data-pid"));
        try {
          const res = await apiFetch("/api/manual/trade", {
            method: "POST",
            body: { action: "CLOSE", position_id: pid },
          });
          applyDashboardState(res.state);
          showToast(`持仓 #${pid} 已平仓结清`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });
  }

  function renderOrdersAndWatchesPane(orders, watches) {
    const el = document.getElementById("tab-orders");
    if (!orders.length && !watches.length) {
      el.innerHTML = `<div class="empty-state-card">当前没有未成交的限价挂单或激活中的盯盘预案。</div>`;
      return;
    }

    let html = "";
    if (orders.length) {
      const oRows = orders
        .map(
          (o) => `
          <tr>
            <td><span class="mono-id">#${o.order_id}</span> <strong>${escHtml(o.symbol)}</strong></td>
            <td><span class="side-pill ${o.side === "LONG" ? "long" : "short"}">${o.side === "LONG" ? "限价做多" : "限价做空"} ${o.leverage}x</span></td>
            <td>${o.quantity}</td>
            <td>${fmtPrice(o.limit_price)}</td>
            <td class="down">${fmtPrice(o.stop_loss_price)}</td>
            <td>${fmtUsd(o.frozen_margin)}</td>
            <td><button class="table-action-btn close-btn js-cancel-ord" data-oid="${o.order_id}">撤单</button></td>
          </tr>
        `
        )
        .join("");
      html += `
        <div class="sub-header-bar"><strong>未成交分档限价挂单 (${orders.length})</strong></div>
        <table class="data-table" style="margin-bottom:14px;">
          <thead>
            <tr><th>挂单标的</th><th>方向</th><th>数量</th><th>挂单限价</th><th>预设止损</th><th>占用保证金</th><th>操作</th></tr>
          </thead>
          <tbody>${oRows}</tbody>
        </table>
      `;
    }

    if (watches.length) {
      const wRows = watches
        .map((w) => {
          const preset = w.preset_action
            ? `<span class="soft-tag warm">自动减风险 · ${escHtml(w.preset_action.type)} ${
                w.preset_action.stop_loss_price ? "@ " + fmtPrice(w.preset_action.stop_loss_price) : ""
              }</span>`
            : `<span class="soft-tag info">触达唤醒复核</span>`;
          return `
            <tr>
              <td><span class="mono-id">#${w.watch_id}</span> <strong>${escHtml(w.symbol)}</strong></td>
              <td><span class="soft-tag warm">${escHtml(w.kind)}</span></td>
              <td>${w.level ? fmtPrice(w.level) : fmtTime(w.at_ms)}</td>
              <td>${preset}</td>
              <td>${escHtml(w.note)}</td>
            </tr>
          `;
        })
        .join("");
      html += `
        <div class="sub-header-bar"><strong>盯盘条件预案 (Watches: ${watches.length})</strong></div>
        <table class="data-table">
          <thead>
            <tr><th>监控标的</th><th>触发方式</th><th>关键价位/时间</th><th>联动预设动作</th><th>观察备注</th></tr>
          </thead>
          <tbody>${wRows}</tbody>
        </table>
      `;
    }

    el.innerHTML = html;
    el.querySelectorAll(".js-cancel-ord").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const oid = Number(btn.getAttribute("data-oid"));
        try {
          const res = await apiFetch("/api/manual/trade", {
            method: "POST",
            body: { action: "CANCEL_ORDER", order_id: oid },
          });
          applyDashboardState(res.state);
          showToast(`挂单 #${oid} 已撤销`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });
  }

  function renderClosedReplayPane(closed) {
    const el = document.getElementById("tab-closed");
    if (!closed.length) {
      el.innerHTML = `<div class="empty-state-card">尚无已平仓交易记录。平仓后将在此展示 24h MFE/MAE 路径与四档止损宽度反事实推演。</div>`;
      return;
    }

    const rows = closed
      .map((cp) => {
        const rep = cp.replay || {};
        const pnl = Number(cp.realized_pnl || 0);
        const rVal =
          rep.realized_r !== null && rep.realized_r !== undefined
            ? `${rep.realized_r >= 0 ? "+" : ""}${Number(rep.realized_r).toFixed(2)}R`
            : "--";
        const mfeStr =
          rep.mfe_r !== null && rep.mfe_r !== undefined ? `+${Number(rep.mfe_r).toFixed(2)}R` : "0.00R";
        const maeStr =
          rep.mae_r !== null && rep.mae_r !== undefined ? `-${Number(rep.mae_r).toFixed(2)}R` : "0.00R";
        const washedHtml = rep.was_washed_out
          ? `<span class="soft-tag terracotta">噪音扫损 (Washed Out)</span>`
          : `<span class="soft-tag">${escHtml(cp.close_kind || "正常平仓")}</span>`;

        const cfHtml = (rep.width_outcomes || [])
          .map((wo) => {
            const cls = wo.outcome === "TARGET" ? "target" : wo.outcome === "STOP" ? "stop" : "";
            const nr = Number(wo.net_r || 0);
            return `<span class="cf-chip ${cls}">${wo.stop_width_x}x ${wo.outcome} (${nr >= 0 ? "+" : ""}${nr.toFixed(1)}R)</span>`;
          })
          .join("");

        return `
          <tr>
            <td style="white-space:nowrap;"><span class="mono-id">#${cp.position_id}</span> <strong>${escHtml(cp.symbol)}</strong> <span class="side-pill ${cp.side === "LONG" ? "long" : "short"}">${cp.side === "LONG" ? "多" : "空"}</span></td>
            <td style="white-space:nowrap;">${fmtPrice(cp.entry_price)} &rarr; ${fmtPrice(cp.exit_price)}</td>
            <td class="${pnl >= 0 ? "up" : "down"}" style="white-space:nowrap;"><strong>${fmtUsd(pnl, true)}</strong> (${rVal})</td>
            <td style="white-space:nowrap;"><span class="up">${mfeStr}</span> / <span class="down">${maeStr}</span></td>
            <td>${washedHtml}</td>
            <td><div class="cf-grid">${cfHtml || "--"}</div></td>
            <td>
              <button class="table-action-btn ${cp.debriefed ? "" : "debrief-btn"} js-debrief-one" data-pid="${cp.position_id}">
                ${cp.debriefed ? "已归档" : "复盘入账"}
              </button>
            </td>
          </tr>
        `;
      })
      .join("");

    el.innerHTML = `
      <div class="sub-header-bar">
        <span>客观路径重放与 1.0x / 1.5x / 2.0x / 3.0x 止损宽度反事实比较</span>
        <button id="btn-debrief-all" class="table-action-btn debrief-btn">一键复盘全部未归档交易</button>
      </div>
      <table class="data-table">
        <thead>
          <tr>
            <th>平仓标的</th>
            <th>入场 &rarr; 出场</th>
            <th>已实现盈亏</th>
            <th>最大顺/逆向 (MFE/MAE)</th>
            <th>离场诊断</th>
            <th>24h 反事实止损宽度推演</th>
            <th>经验归档</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
    `;

    el.querySelectorAll(".js-debrief-one").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const pid = Number(btn.getAttribute("data-pid"));
        try {
          const res = await apiFetch("/api/trades/debrief", {
            method: "POST",
            body: { position_id: pid },
          });
          applyDashboardState(res.state);
          showToast(`交易 #${pid} 已完成反事实复盘并沉淀至经验账本`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });

    const btnAll = document.getElementById("btn-debrief-all");
    if (btnAll) {
      btnAll.addEventListener("click", async () => {
        try {
          const res = await apiFetch("/api/trades/debrief", { method: "POST", body: {} });
          applyDashboardState(res.state);
          showToast(`已完成 ${res.reports.length} 笔平仓交易复盘结算`);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }
  }

  function renderExperiencesPane(experiences, renderedMemory) {
    const el = document.getElementById("tab-experiences");
    const rows = experiences
      .map((e) => {
        const pnl = Number(e.total_net_pnl || 0);
        const kindBadge =
          e.kind === "RULE"
            ? `<span class="soft-tag warm">已验证规则 · ${escHtml(e.direction)}</span>`
            : `<span class="soft-tag">待验证假设 · ${escHtml(e.kind)}</span>`;
        const pinHtml = e.pinned ? ` <span class="soft-tag terracotta">常驻</span>` : "";
        return `
          <tr>
            <td><span class="exp-cite-pill">#${e.exp_id}</span></td>
            <td>${kindBadge}${pinHtml}</td>
            <td>${escHtml(e.statement)}</td>
            <td style="white-space:nowrap;">${e.total_trades} 笔</td>
            <td class="${pnl >= 0 ? "up" : "down"}" style="white-space:nowrap;">${fmtUsd(pnl, true)}</td>
            <td class="accent" style="white-space:nowrap;"><strong>${e.citations_count}</strong> 次</td>
          </tr>
        `;
      })
      .join("");

    el.innerHTML = `
      <table class="data-table">
        <thead>
          <tr>
            <th>编号</th>
            <th>经验状态</th>
            <th>纪律规则与假设摘要</th>
            <th>样本数</th>
            <th>关联净盈亏</th>
            <th>AI 引用次数</th>
          </tr>
        </thead>
        <tbody>${rows}</tbody>
      </table>
      <div class="memory-preview-box">
        <div class="memory-preview-title">✦ 唤醒时自动注入 AI 上下文的「经验账本」片段</div>
        <pre>${escHtml(renderedMemory || "（暂无达到晋升门槛的常驻规则）")}</pre>
      </div>
    `;
  }

  // ---------------------------------------------------------------------------
  // Right Column: Settings, Claude Step Capsules & Natural Cards
  // ---------------------------------------------------------------------------

  function renderSettingsAndNote() {
    const dash = state.dashboard;
    const cfg = dash.config || {};
    const rc = dash.risk_config || {};
    const byok = dash.byok || {};

    const modeSelect = document.getElementById("cfg-agent-mode");
    const byokBox = document.getElementById("byok-fields");
    if (document.activeElement !== modeSelect) {
      modeSelect.value = cfg.agent_mode || "builtin";
    }
    byokBox.classList.toggle("hidden", modeSelect.value !== "byok");

    const urlInput = document.getElementById("cfg-base-url");
    const modelInput = document.getElementById("cfg-model");
    const hCheck = document.getElementById("cfg-harness-enabled");
    const acCheck = document.getElementById("cfg-anti-churn-enabled");
    const levInput = document.getElementById("cfg-lev-max");
    const marginInput = document.getElementById("cfg-margin-max");
    const wlInput = document.getElementById("cfg-whitelist");

    if (document.activeElement !== urlInput && byok.base_url) urlInput.value = byok.base_url;
    if (document.activeElement !== modelInput && byok.model) modelInput.value = byok.model;
    hCheck.checked = Boolean(dash.harness_enabled);
    if (acCheck) {
      acCheck.checked = cfg.anti_churn_enabled !== undefined ? Boolean(cfg.anti_churn_enabled) : true;
    }
    if (document.activeElement !== levInput && rc.leverage_max) levInput.value = rc.leverage_max;
    if (document.activeElement !== marginInput && rc.margin_pct_max) marginInput.value = rc.margin_pct_max;
    if (document.activeElement !== wlInput && rc.symbol_whitelist) {
      wlInput.value = rc.symbol_whitelist.join(",");
    }

    const pill = document.getElementById("mode-summary-pill");
    const modeLabel = (cfg.agent_mode || "builtin") === "builtin" ? "内置量化" : "自备模型";
    const acSuffix = cfg.anti_churn_enabled === false ? "" : " + 防磨损";
    pill.textContent = `${modeLabel} · ${dash.harness_enabled ? "门禁开启" : "门禁关闭"}${acSuffix}`;

    if (cfg.autopilot_enabled !== undefined) {
      state.autoPilotEnabled = Boolean(cfg.autopilot_enabled);
    }
    if (cfg.autopilot_mode) {
      state.autoPilotMode = cfg.autopilot_mode;
    }
    if (cfg.last_autopilot_wake_ms) {
      state.lastAutoWakeMs = Number(cfg.last_autopilot_wake_ms);
    }
    updateAutoPilotButtonUI();

    const noteBanner = document.getElementById("queued-note-banner");
    if (dash.owner_note) {
      noteBanner.classList.remove("hidden");
      noteBanner.textContent = `📝 待执行便签（AI 下次看盘将自动读取并清空）：「${dash.owner_note}」`;
    } else if (dash.armed_drift_gate) {
      noteBanner.classList.remove("hidden");
      noteBanner.textContent = `🛡️ 已准备报价漂移保护演练：下次看盘读取 ${dash.armed_drift_gate.symbol} 后将模拟 ${dash.armed_drift_gate.pct}% 跳价，展示 QuoteDriftGate 拦截与重算。`;
    } else {
      noteBanner.classList.add("hidden");
    }
  }

  function clearStreamEmptyPlaceholder() {
    const list = document.getElementById("live-stream-list");
    if (!list) return null;
    const empty = list.querySelector(".empty-state-card");
    if (empty) empty.remove();
    return list;
  }

  function ensureTurnCard(roundNo, wakeKind, stage, heldSymbols, consumedNote) {
    const list = clearStreamEmptyPlaceholder();
    if (!list) return null;

    if (roundNo && state.activeTurnCardByRound[roundNo]) {
      return state.activeTurnCardByRound[roundNo];
    }

    const card = document.createElement("div");
    card.className = "turn-group-card";
    const kindText = WAKE_KIND_LABELS[wakeKind] || wakeKind || "自主唤醒";
    const stagePill =
      stage === 1
        ? `<span class="soft-tag warm">第一阶段 · 持仓优先核验</span>`
        : `<span class="soft-tag">全盘扫描</span>`;

    card.innerHTML = `
      <div class="turn-group-head">
        <span>✦ 第 ${escHtml(roundNo || "?")} 轮看盘 · ${escHtml(kindText)}</span>
        <span class="turn-time">${fmtTime(Date.now())}</span>
      </div>
      <div class="capsules-stack">
        <div class="step-capsule">
          <span class="cap-icon">🧭</span>
          <span>进入唤醒上下文 ${stagePill}${
            (heldSymbols || []).length ? ` · 在途持仓：<strong>${escHtml(heldSymbols.join(", "))}</strong>` : ""
          }</span>
        </div>
        ${
          consumedNote
            ? `<div class="step-capsule skill-cap"><span class="cap-icon">📝</span><span>已读取并执行您的便签：「${escHtml(consumedNote)}」</span></div>`
            : ""
        }
      </div>
      <div class="turn-conclusion-slot"></div>
    `;

    list.prepend(card);
    while (list.children.length > 35) {
      list.removeChild(list.lastElementChild);
    }

    if (roundNo) {
      state.activeTurnCardByRound[roundNo] = card;
    }
    return card;
  }

  function appendCapsuleToRound(roundNo, capsuleClass, icon, htmlContent) {
    const card = ensureTurnCard(roundNo, "MANUAL_WAKE", 2, [], null);
    if (!card) return;
    const stack = card.querySelector(".capsules-stack");
    if (!stack) return;

    const cap = document.createElement("div");
    cap.className = `step-capsule ${capsuleClass}`.trim();
    cap.innerHTML = `<span class="cap-icon">${icon}</span><div style="flex:1;">${htmlContent}</div>`;
    stack.appendChild(cap);
  }

  function appendStandaloneCapsule(capsuleClass, icon, htmlContent) {
    const list = clearStreamEmptyPlaceholder();
    if (!list) return;
    const cap = document.createElement("div");
    cap.className = `step-capsule ${capsuleClass}`.trim();
    cap.innerHTML = `<span class="cap-icon">${icon}</span><div style="flex:1;">${htmlContent}</div>`;
    list.prepend(cap);
    while (list.children.length > 35) {
      list.removeChild(list.lastElementChild);
    }
  }

  function populateTurnConclusion(roundNo, evObj, reasoningText) {
    const card = ensureTurnCard(roundNo, "MANUAL_WAKE", 2, [], null);
    if (!card) return;
    const slot = card.querySelector(".turn-conclusion-slot");
    if (!slot) return;

    const ver = evObj.verification || {};
    const cites = (ver.recorded_exp_citations || []).map((id) => `#${id}`).join(", ") || "无";
    const groundTag = ver.grounding_ok
      ? `<span class="up">✓ 数据锚定核验通过</span>`
      : `<span class="down">⚠ 存在未锚定数值</span>`;

    slot.innerHTML = `
      <div class="assistant-reply-box" data-round-reply="${escHtml(roundNo)}">
        ${
          reasoningText
            ? formatReasoningHtml(reasoningText)
            : `<div class="reply-segment">正在整理最终决策摘要…</div>`
        }
      </div>
      <div class="turn-footer-meta">
        ${groundTag}
        <span>· 执行动作 <strong>${evObj.actions_count ?? 0}</strong> 笔</span>
        <span>· 引用规则 <strong>${escHtml(cites)}</strong></span>
        <span>· 结案净值 <strong>${fmtUsd(evObj.equity_after)}</strong></span>
      </div>
    `;
  }

  function syncLatestDecisionReasoningIntoStream() {
    if (!state.dashboard || !Array.isArray(state.dashboard.decisions)) return;
    state.dashboard.decisions.slice(0, 5).forEach((d) => {
      const box = document.querySelector(`[data-round-reply="${d.round_no}"]`);
      if (box && d.reasoning) {
        box.innerHTML = formatReasoningHtml(d.reasoning);
      }
    });
  }

  // ---------------------------------------------------------------------------
  // Real-Time LIVE_TICK Handler (Every 2 Seconds!)
  // ---------------------------------------------------------------------------

  function handleLiveTick(frame) {
    state.lastLiveTickMs = frame.timestamp_ms || Date.now();
    if (state.dashboard) {
      state.dashboard.market_mode = frame.market_mode || "LIVE";
      if (frame.account) {
        state.dashboard.account = frame.account;
        renderTopStrip();
        if (state.activeTab === "positions") {
          renderPositionsPane(frame.account.positions || []);
        }
      }
      renderMarketModeStatus();
    }

    if (
      state.klinesBundle &&
      frame.symbol === state.symbol &&
      frame.interval === state.interval &&
      frame.latest_bar
    ) {
      const bars = state.klinesBundle.bars || [];
      const incoming = frame.latest_bar;
      if (bars.length > 0) {
        const lastBar = bars[bars.length - 1];
        if (Number(lastBar.open_time) === Number(incoming.open_time)) {
          if (frame.prev_bar && bars.length >= 2 && Number(bars[bars.length - 2].open_time) === Number(frame.prev_bar.open_time)) {
            Object.assign(bars[bars.length - 2], frame.prev_bar);
          }
          Object.assign(lastBar, incoming);
        } else if (Number(incoming.open_time) > Number(lastBar.open_time)) {
          if (frame.prev_bar && Number(lastBar.open_time) === Number(frame.prev_bar.open_time)) {
            Object.assign(lastBar, frame.prev_bar);
          }
          bars.push(incoming);
          if (bars.length > 240) bars.shift();
        }
      } else {
        bars.push(incoming);
      }

      if (state.klinesBundle.snapshot) {
        state.klinesBundle.snapshot.mark_price = frame.mark_price;
        state.klinesBundle.snapshot.last_price = frame.mark_price;
      }
      if (frame.indicators) {
        state.klinesBundle.indicators = Object.assign(
          {},
          state.klinesBundle.indicators || {},
          frame.indicators
        );
      }

      renderQuoteStrip();
      drawCandlestickChart();
    }
  }

  function handleSSEEvent(evObj) {
    if (!evObj || !evObj.event) return;
    const et = evObj.event;

    if (et === "LIVE_TICK") {
      handleLiveTick(evObj);
    } else if (et === "WAKE_START") {
      setBusy(true);
      updateAutoPilotButtonUI();
      ensureTurnCard(
        evObj.round_no,
        evObj.wake_kind,
        evObj.stage,
        evObj.held_symbols || [],
        evObj.consumed_owner_note
      );
    } else if (et === "SKILL_LOADED") {
      appendCapsuleToRound(
        evObj.round_no,
        "skill-cap",
        "✦",
        `启用战术技能 <strong>${escHtml(evObj.skill_name)}</strong> <span style="opacity:0.8;">(${escHtml(evObj.family)})</span>`
      );
    } else if (et === "TOOL_RESULT") {
      if (evObj.concurrent && Array.isArray(evObj.batch_tools)) {
        appendCapsuleToRound(
          evObj.round_no,
          "read-cap",
          "🔍",
          `并发读取 ${evObj.batch_tools.length} 项客观数据：<span>${escHtml(evObj.batch_tools.join(" · "))}</span>`
        );
      } else {
        const isTrade = [
          "open_position",
          "close_position",
          "reverse_position",
          "set_stop_loss",
          "set_take_profit",
          "cancel_order",
          "set_watch",
        ].includes(evObj.tool);
        appendCapsuleToRound(
          evObj.round_no,
          isTrade && evObj.ok ? "trade-cap" : "",
          evObj.ok ? "✓" : "⚠",
          `${isTrade ? "执行交易指令" : "调用工具"} <strong>${escHtml(evObj.tool)}</strong> ${
            evObj.ok ? "已完成" : "未通过校验"
          }`
        );
      }
    } else if (et === "GATE_BLOCKED") {
      appendCapsuleToRound(
        evObj.round_no,
        "gate-cap",
        "🛡️",
        `<div class="cap-title">安全护栏拦截 · ${escHtml(evObj.gate)}</div><div>${escHtml(evObj.error)}</div>`
      );
    } else if (et === "STAGE_UNLOCKED") {
      appendCapsuleToRound(
        evObj.round_no,
        "trade-cap",
        "🔓",
        `第一阶段持仓承诺核验完毕，已解锁第二阶段全盘扫描权限`
      );
    } else if (et === "WAKE_COMPLETE") {
      setBusy(false);
      state.lastAutoWakeMs = Date.now();
      populateTurnConclusion(evObj.round_no, evObj, evObj.final_text || null);
      updateAutoPilotButtonUI();
    } else if (et === "SIM_BAR_STEP") {
      const evTags = (evObj.events || []).map((e) => `${e.kind} (${e.symbol})`).join("、");
      if (evTags || evObj.step === evObj.total_steps) {
        appendStandaloneCapsule(
          evTags ? "skill-cap" : "",
          "⏱",
          `沙盒快进 (${evObj.step}/${evObj.total_steps}) · 当前净值 <strong>${fmtUsd(evObj.equity)}</strong>${
            evTags ? ` · 触发：<strong>${escHtml(evTags)}</strong>` : ""
          }`
        );
      }
    } else if (et === "STATE_UPDATED") {
      refreshAll()
        .then(() => syncLatestDecisionReasoningIntoStream())
        .catch(() => {});
    }
  }

  function renderDecisionAccordion() {
    const decisions = (state.dashboard && state.dashboard.decisions) || [];
    document.getElementById("cnt-decisions").textContent = String(decisions.length);
    const box = document.getElementById("decision-accordion");
    if (!decisions.length) {
      box.innerHTML = `<div class="empty-state-card">暂无历史决策归档。</div>`;
      return;
    }

    const newestRound = String(decisions[0].round_no);
    if (state.lastAutoOpenedRound !== newestRound) {
      if (state.lastAutoOpenedRound !== null) {
        state.expandedDecisionRounds.delete(state.lastAutoOpenedRound);
      }
      state.expandedDecisionRounds.add(newestRound);
      state.lastAutoOpenedRound = newestRound;
    }

    box.innerHTML = decisions
      .map((d) => {
        const rKey = String(d.round_no);
        const isOpen = state.expandedDecisionRounds.has(rKey);
        const skillsHtml = (d.loaded_skills || [])
          .map((s) => `<span class="soft-tag warm">✦ ${escHtml(s)}</span>`)
          .join("");
        const actHtml = (d.actions || [])
          .map(
            (a) =>
              `<span class="soft-tag info">✓ ${escHtml(a.tool)} ${escHtml(
                (a.arguments && a.arguments.symbol) || ""
              )}</span>`
          )
          .join("");
        const kindLabel = WAKE_KIND_LABELS[d.wake_kind] || d.wake_kind;
        const tsText = d.timestamp_ms || d.created_at_ms ? ` · ${fmtTime(d.timestamp_ms || d.created_at_ms)}` : "";
        return `
          <details class="decision-card" data-round-no="${escHtml(rKey)}" ${isOpen ? "open" : ""}>
            <summary>
              <span class="decision-summary-left">
                <span class="decision-caret">▸</span>
                <span>第 ${escHtml(rKey)} 轮 · ${escHtml(kindLabel)}${escHtml(tsText)}</span>
              </span>
              <span class="num" style="color:var(--text-muted);font-weight:500;white-space:nowrap;">${(d.actions || []).length} 笔动作 · ${fmtUsd(d.equity_after)}</span>
            </summary>
            <div class="decision-detail">
              <div class="decision-pills-row">
                ${skillsHtml || '<span class="soft-tag">直接工具模式</span>'}
                ${actHtml || '<span class="soft-tag">本轮观望</span>'}
              </div>
              ${formatReasoningHtml(d.reasoning || "")}
            </div>
          </details>
        `;
      })
      .join("");

    box.querySelectorAll("details.decision-card").forEach((det) => {
      det.addEventListener("toggle", () => {
        const rk = det.getAttribute("data-round-no");
        if (!rk) return;
        if (det.open) {
          state.expandedDecisionRounds.add(rk);
        } else {
          state.expandedDecisionRounds.delete(rk);
        }
      });
    });
  }

  // ---------------------------------------------------------------------------
  // SSE Stream Connection
  // ---------------------------------------------------------------------------

  function connectSSE() {
    if (state.sse) {
      state.sse.close();
    }
    const dot = document.getElementById("sse-dot");
    const statusTxt = document.getElementById("sse-status-text");

    const es = new EventSource("/api/events");
    state.sse = es;

    es.onopen = () => {
      dot.className = "sse-dot live";
      statusTxt.textContent = "实时工作台在线";
    };

    es.onerror = () => {
      dot.className = "sse-dot offline";
      statusTxt.textContent = "连接重连中…";
    };

    const eventTypes = [
      "LIVE_TICK",
      "WAKE_START",
      "MODEL_STEP",
      "SKILL_LOADED",
      "GATE_BLOCKED",
      "TOOL_RESULT",
      "STAGE_UNLOCKED",
      "WAKE_COMPLETE",
      "SIM_BAR_STEP",
      "STATE_UPDATED",
    ];

    eventTypes.forEach((evType) => {
      es.addEventListener(evType, (e) => {
        try {
          handleSSEEvent(JSON.parse(e.data));
        } catch (_) {}
      });
    });

    es.onmessage = (e) => {
      try {
        handleSSEEvent(JSON.parse(e.data));
      } catch (_) {}
    };
  }

  // ---------------------------------------------------------------------------
  // Interactive Controls
  // ---------------------------------------------------------------------------

  function setBusy(flag) {
    state.busy = flag;
    ["btn-wake-ai", "btn-step-1", "btn-step-3-auto"].forEach((id) => {
      const b = document.getElementById(id);
      if (b) b.disabled = flag;
    });
  }

  async function submitOwnerNoteText(noteText) {
    const res = await apiFetch("/api/owner-note", {
      method: "POST",
      body: { note: noteText },
    });
    applyDashboardState(res.state);
    showToast(noteText ? "便签已递交，AI 下次看盘将自动照办" : "已清空待读便签");
  }

  function bindControls() {
    document.querySelectorAll("#interval-tabs .seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.interval = btn.getAttribute("data-interval");
        document.querySelectorAll("#interval-tabs .seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        refreshKlinesOnly().catch((e) => showToast(e.message, true));
      });
    });

    document.querySelectorAll(".ledger-tab").forEach((tab) => {
      tab.addEventListener("click", () => {
        const target = tab.getAttribute("data-tab");
        state.activeTab = target;
        document.querySelectorAll(".ledger-tab").forEach((t) => t.classList.remove("active"));
        document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
        tab.classList.add("active");
        const pane = document.getElementById(`tab-${target}`);
        if (pane) pane.classList.add("active");
      });
    });

    // Switch back from Sandbox Replay to Live Binance Market
    document.getElementById("btn-back-to-live").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/market/live", { method: "POST", body: {} });
        applyDashboardState(res.state);
        showToast("已切回币安实盘实时行情，每 2 秒自动同步最新 K 线");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Auto-Pilot, Rhythm Select & Single Wake Buttons
    const rhythmSel = document.getElementById("autopilot-rhythm");
    if (rhythmSel) {
      state.autoPilotMode = rhythmSel.value || "bar_close";
      rhythmSel.addEventListener("change", async (ev) => {
        const newMode = ev.target.value || "bar_close";
        state.autoPilotMode = newMode;
        try {
          const res = await apiFetch("/api/config", {
            method: "POST",
            body: { autopilot_mode: newMode },
          });
          applyDashboardState(res.state);
          showToast(
            newMode === "bar_close"
              ? "已切换为「5m 收线 + 预警触发」静默防抖模式"
              : "已切换为「25s 演示快巡」高频演示模式"
          );
        } catch (err) {
          showToast(err.message, true);
        }
      });
    }

    document.getElementById("btn-autopilot").addEventListener("click", () => {
      toggleAutoPilot();
    });

    document.getElementById("btn-wake-ai").addEventListener("click", () => {
      runSingleWake("MANUAL_WAKE");
    });

    // Owner Note Input + Quick-Note Chips
    const sendNoteFn = async () => {
      const inp = document.getElementById("owner-note-input");
      const val = inp.value.trim();
      try {
        await submitOwnerNoteText(val);
        inp.value = "";
      } catch (err) {
        showToast(err.message, true);
      }
    };
    document.getElementById("btn-send-note").addEventListener("click", sendNoteFn);
    document.getElementById("owner-note-input").addEventListener("keydown", (ev) => {
      if (ev.key === "Enter") sendNoteFn();
    });

    document.querySelectorAll(".quick-note-chip").forEach((chip) => {
      chip.addEventListener("click", async () => {
        const noteText = chip.getAttribute("data-note") || "";
        try {
          await submitOwnerNoteText(noteText);
        } catch (err) {
          showToast(err.message, true);
        }
      });
    });

    // Sandbox Controls (inside collapsible Sandbox Drawer)
    document.getElementById("btn-step-1").addEventListener("click", async () => {
      setBusy(true);
      try {
        const res = await apiFetch("/api/sim/step", {
          method: "POST",
          body: { bars: 1, auto_wake: false },
        });
        applyDashboardState(res.state);
        showToast("已快进 1 根 5m K 线（点击图表右上角可随时切回实时行情）");
      } catch (err) {
        showToast(err.message, true);
      } finally {
        setBusy(false);
        updateAutoPilotButtonUI();
      }
    });

    document.getElementById("btn-step-3-auto").addEventListener("click", async () => {
      setBusy(true);
      try {
        const res = await apiFetch("/api/sim/step", {
          method: "POST",
          body: { bars: 3, auto_wake: true },
        });
        applyDashboardState(res.state);
        if (res.wake_outcome) {
          populateTurnConclusion(
            res.wake_outcome.round_no,
            {
              verification: res.wake_outcome.verification,
              actions_count: (res.wake_outcome.actions || []).length,
              equity_after: res.wake_outcome.account_after && res.wake_outcome.account_after.equity,
            },
            res.wake_outcome.final_text
          );
        }
      } catch (err) {
        showToast(err.message, true);
      } finally {
        setBusy(false);
        updateAutoPilotButtonUI();
      }
    });

    document.getElementById("btn-manual-long").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/manual/trade", {
          method: "POST",
          body: { action: "OPEN", symbol: state.symbol, side: "LONG" },
        });
        applyDashboardState(res.state);
        showToast(`已手动市价做多 ${state.symbol}（已自动附带保护止损）`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.getElementById("btn-manual-short").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/manual/trade", {
          method: "POST",
          body: { action: "OPEN", symbol: state.symbol, side: "SHORT" },
        });
        applyDashboardState(res.state);
        showToast(`已手动市价做空 ${state.symbol}（已自动附带保护止损）`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.getElementById("btn-flash-jump").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/manual/trade", {
          method: "POST",
          body: {
            action: "PRICE_JUMP",
            symbol: state.symbol,
            inject_price_jump_pct: -1.5,
            arm_drift_gate: true,
          },
        });
        applyDashboardState(res.state);
        appendStandaloneCapsule(
          "gate-cap",
          "⚡",
          `<div class="cap-title">已模拟 -1.5% 价格闪动 (${escHtml(state.symbol)})</div><div>标记价已由 ${fmtPrice(
            res.jump.old_mark_price
          )} 变为 <strong>${fmtPrice(
            res.jump.new_mark_price
          )}</strong>，现在点击「✦ 立即看一次盘」即可观察 QuoteDriftGate 门禁保护。</div>`
        );
        showToast(`${state.symbol} 已模拟 -1.5% 波动，点击「✦ 立即看一次盘」体验漂移门禁保护`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    // Settings Mode Switch & Save
    document.getElementById("cfg-agent-mode").addEventListener("change", (ev) => {
      document.getElementById("byok-fields").classList.toggle("hidden", ev.target.value !== "byok");
    });

    document.getElementById("btn-save-config").addEventListener("click", async () => {
      const acEl = document.getElementById("cfg-anti-churn-enabled");
      const payload = {
        agent_mode: document.getElementById("cfg-agent-mode").value,
        harness_enabled: document.getElementById("cfg-harness-enabled").checked,
        anti_churn_enabled: acEl ? acEl.checked : true,
        leverage_max: Number(document.getElementById("cfg-lev-max").value || 20),
        margin_pct_max: Number(document.getElementById("cfg-margin-max").value || 25),
        symbol_whitelist: document.getElementById("cfg-whitelist").value,
        byok: {
          base_url: document.getElementById("cfg-base-url").value.trim(),
          model: document.getElementById("cfg-model").value.trim(),
        },
      };
      const rawKey = document.getElementById("cfg-api-key").value.trim();
      if (rawKey) payload.byok.api_key = rawKey;

      try {
        const res = await apiFetch("/api/config", { method: "POST", body: payload });
        applyDashboardState(res.state);
        showToast("模型与风控设置已更新");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.getElementById("btn-harness-badge").addEventListener("click", async () => {
      if (!state.dashboard) return;
      const nextVal = !state.dashboard.harness_enabled;
      try {
        const res = await apiFetch("/api/config", {
          method: "POST",
          body: { harness_enabled: nextVal },
        });
        applyDashboardState(res.state);
        showToast(`技能门禁已切换为：${nextVal ? "开启（受控技能模式）" : "关闭（直接工具模式）"}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.getElementById("btn-reset-sim").addEventListener("click", async () => {
      try {
        const res = await apiFetch("/api/sim/reset", { method: "POST", body: {} });
        state.activeTurnCardByRound = {};
        state.expandedDecisionRounds.clear();
        state.lastAutoOpenedRound = null;
        applyDashboardState(res.state);
        showToast("模拟账户已恢复至 $100,000.00 初始状态");
      } catch (err) {
        showToast(err.message, true);
      }
    });

    document.getElementById("btn-clear-stream").addEventListener("click", () => {
      state.activeTurnCardByRound = {};
      document.getElementById("live-stream-list").innerHTML = `
        <div class="empty-state-card">
          <div class="empty-icon">✦</div>
          <p>思考记录已清空，随时可点击上方 <strong>▶ 开启自动盯盘</strong> 或 <strong>✦ 立即看一次盘</strong>。</p>
        </div>
      `;
    });
  }

  // ---------------------------------------------------------------------------
  // Bootstrap
  // ---------------------------------------------------------------------------

  document.addEventListener("DOMContentLoaded", () => {
    initThemeAndGuide();
    initAutoPilotUITicker();
    bindChartInteractions();
    bindControls();
    connectSSE();
    refreshAll().catch((err) => showToast(`加载状态失败：${err.message}`, true));
  });
})();
