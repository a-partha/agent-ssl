(() => {
  // Replace with your live URLs before publishing.
  const GITHUB_URL = "https://github.com/a-partha/agent-ssl";
  const LINKEDIN_URL = "https://www.linkedin.com/in/ani-partha/";

  const COLORS = {
    emerald: "#059669",
    blue: "#0369A1",
    amber: "#B45309",
    slate: "#64748B",
    slateDark: "#334155",
    white: "#FFFFFF",
    ink: "#0F172A",
    muted: "#475569",
    borderStrong: "#94A3B8",
    hairline: "#E2E8F0",
    grid: "#F1F5F9",
    surface: "#F8FAFC",
    trend: "rgba(15, 23, 42, 0.45)",
    transparent: "rgba(255, 255, 255, 0)",
  };

  const FONT = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  const PLOTLY_CFG = { displayModeBar: false, scrollZoom: false, doubleClick: false, responsive: true };
  const BASELINE_LINE = { color: COLORS.slate, width: 2.2, dash: "dash" };
  const ORACLE_LINE = { color: COLORS.ink, width: 2.4, dash: "dot" };

  // Standardized chart heights and top margins
  const CHART_HEIGHT_PAIRED = 300;
  const CHART_HEIGHT_FULL = 340;
  const MARGIN_TOP_LEGEND = 40;
  const MARGIN_TOP_PLAIN = 14;
  const COMPACT_MEDIA = window.matchMedia("(max-width: 720px)");

  const state = {
    manifest: null,
    cache: {},
    data: null,
    split: null,
    budgetIndex: 0,
    track: null,
    capacityPct: 3,
    activeTab: "pr",
  };

  const sankeyState = {
    activeKey: null,
    pinnedByTap: false,
    tooltips: {},
    globalBound: false,
  };

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const fmt4 = (v) => (v == null || Number.isNaN(Number(v)) ? "N/A" : Number(v).toFixed(4));
  const fmtInt = (v) => Number(v || 0).toLocaleString("en-US");

  function toFiniteNumber(v) {
    if (v == null || v === "") return null;
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  }

  function getAgentType(programId) {
    const id = String(programId ?? "").trim();
    if (!id) return "";
    if (id.startsWith("AgentSSL")) return "AgentSSL";
    if (id.startsWith("AgentSL")) return "AgentSL";
    return id.split("_")[0];
  }

  function getFeedbackType(programId) {
    const id = String(programId ?? "").trim();
    if (!id) return "";
    if (id.includes("_N_") || id.endsWith("_N")) return "Noisy Validation";
    if (id.includes("_U_") || id.endsWith("_U")) return "Unsupervised Metrics";
    return "";
  }

  function getBestPrecisionPoint(curve) {
    if (!Array.isArray(curve) || curve.length === 0) return null;
    let best = null;
    for (const row of curve) {
      const precision = toFiniteNumber(row?.true_fraud_pct);
      const capacityPct = toFiniteNumber(row?.capacity_pct);
      if (precision === null || capacityPct === null) continue;
      if (
        best === null ||
        precision > best.precision ||
        (precision === best.precision && capacityPct < best.capacityPct)
      ) {
        best = { precision, capacityPct };
      }
    }
    return best;
  }
  const isCompactViewport = () => COMPACT_MEDIA.matches;

  function clearLoading(el) {
    if (!el) return;
    el.classList.remove("is-loading");
    el.removeAttribute("aria-busy");
  }

  function syncSliderFill(slider) {
    if (!slider) return;
    const min = Number(slider.min || 0);
    const max = Number(slider.max || 100);
    const val = Number(slider.value || 0);
    const pct = max > min ? ((val - min) / (max - min)) * 100 : 0;
    slider.style.setProperty("--range-pct", `${Math.max(0, Math.min(100, pct))}%`);
  }

  // Single shared KPI Card component (Hero, Section 04, Section 05)
  function kpiCard({ label, value, sub = "", isWinner = false }) {
    return (
      `<div class="kpi-card${isWinner ? " kpi-card--winner" : ""}">` +
      `<div class="kpi-label">${label}</div>` +
      `<div class="kpi-value">${value}</div>` +
      (sub ? `<div class="kpi-sub">${sub}</div>` : "") +
      `</div>`
    );
  }

  // Executive Insight strip (high-contrast dark bar with emerald dot + eyebrow)
  function takeawayCallout(eyebrow, bodyHtml) {
    return (
      `<div class="callout">` +
      `<div class="callout-eyebrow"><span class="callout-dot" aria-hidden="true"></span><span>${esc(eyebrow)}</span></div>` +
      `<div class="callout-body">${bodyHtml}</div>` +
      `</div>`
    );
  }

  // Standardized Plotly layout defaults across all charts
  function editorialLayout(opts = {}) {
    const {
      height = CHART_HEIGHT_FULL,
      hasLegend = true,
      topMargin = null,
      bottomMargin = 46,
      leftMargin = 54,
      rightMargin = 16,
      legendOrientation = "h",
    } = opts;

    const axis = {
      gridcolor: COLORS.grid,
      zeroline: false,
      showline: true,
      linecolor: COLORS.hairline,
      linewidth: 1,
      automargin: true,
      tickfont: { family: FONT, size: 12, color: COLORS.slateDark },
      title: { font: { family: FONT, size: 13, color: COLORS.ink }, standoff: 10 },
      ticks: "outside",
      ticklen: 4,
      tickwidth: 1,
      tickcolor: COLORS.borderStrong,
      fixedrange: true,
    };

    const verticalLegend = legendOrientation === "v";

    return {
      template: "plotly_white",
      height,
      font: { family: FONT, color: COLORS.ink, size: 12 },
      paper_bgcolor: COLORS.white,
      plot_bgcolor: COLORS.white,
      showlegend: hasLegend,
      margin: {
        l: leftMargin,
        r: rightMargin,
        t: topMargin ?? (hasLegend ? MARGIN_TOP_LEGEND : MARGIN_TOP_PLAIN),
        b: bottomMargin,
      },
      hoverlabel: {
        bgcolor: COLORS.white,
        bordercolor: COLORS.borderStrong,
        font: { family: FONT, size: 12, color: COLORS.ink },
        namelength: -1,
      },
      hovermode: "closest",
      dragmode: false,
      legend: hasLegend
        ? {
            orientation: verticalLegend ? "v" : "h",
            yanchor: "bottom",
            y: verticalLegend ? 1.03 : 1.04,
            xanchor: "left",
            x: 0.0,
            font: { family: FONT, size: 12, color: COLORS.slateDark },
            bgcolor: COLORS.transparent,
            tracegroupgap: verticalLegend ? 4 : 10,
          }
        : undefined,
      xaxis: { ...axis },
      yaxis: { ...axis, title: { font: { family: FONT, size: 13, color: COLORS.ink }, standoff: 10 } },
    };
  }

  function applyLinks() {
    document.querySelectorAll('[data-link="github"]').forEach((a) => {
      a.href = GITHUB_URL;
    });
    document.querySelectorAll('[data-link="linkedin"]').forEach((a) => {
      a.href = LINKEDIN_URL;
    });
  }

  function showError(msg) {
    const el = $("error-banner");
    el.textContent = msg;
    el.hidden = false;
    document.querySelectorAll(".is-loading").forEach(clearLoading);
  }

  async function waitForFonts(timeoutMs = 1500) {
    if (!document.fonts || !document.fonts.ready) return;
    try {
      await Promise.race([
        document.fonts.ready,
        new Promise((resolve) => setTimeout(resolve, timeoutMs)),
      ]);
    } catch (_) {
      // Fall back safely if the Font Loading API rejects.
    }
  }

  function bindStickyNav() {
    const nav = $("section-nav");
    const sentinel = $("nav-sentinel");
    if (!nav || !sentinel) return;

    if ("IntersectionObserver" in window) {
      const stickObserver = new IntersectionObserver(
        (entries) => {
          const entry = entries[0];
          const stuck = !entry.isIntersecting && entry.boundingClientRect.top < 0;
          nav.classList.toggle("is-stuck", stuck);
        },
        { threshold: [0] }
      );
      stickObserver.observe(sentinel);
    }

    const links = Array.from(nav.querySelectorAll(".nav-flow-link[data-section]"));
    const sections = links
      .map((link) => document.getElementById(link.dataset.section))
      .filter(Boolean);

    const setActive = (id) => {
      links.forEach((link) => {
        const active = link.dataset.section === id;
        link.classList.toggle("is-active", active);
        if (active) {
          link.setAttribute("aria-current", "location");
        } else {
          link.removeAttribute("aria-current");
        }
      });
    };

    const visibleRatios = new Map();
    if ("IntersectionObserver" in window && sections.length) {
      const sectionObserver = new IntersectionObserver(
        (entries) => {
          entries.forEach((entry) => {
            visibleRatios.set(entry.target.id, entry.isIntersecting ? entry.intersectionRatio : 0);
          });
          let bestId = null;
          let bestRatio = 0;
          for (const sec of sections) {
            const ratio = visibleRatios.get(sec.id) || 0;
            if (ratio > bestRatio) {
              bestRatio = ratio;
              bestId = sec.id;
            }
          }
          if (bestId) setActive(bestId);
        },
        { rootMargin: "-15% 0px -55% 0px", threshold: [0, 0.1, 0.25, 0.5, 0.75] }
      );
      sections.forEach((sec) => sectionObserver.observe(sec));
    }

    let ticking = false;
    window.addEventListener(
      "scroll",
      () => {
        if (ticking) return;
        ticking = true;
        window.requestAnimationFrame(() => {
          ticking = false;
          if (!sections.length) return;
          if (window.scrollY < 80) {
            setActive(sections[0].id);
          } else if (window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24) {
            setActive(sections[sections.length - 1].id);
          }
        });
      },
      { passive: true }
    );

    if (sections.length) setActive(sections[0].id);
  }

  function bindTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const tab = btn.dataset.tab;
        state.activeTab = tab;
        document.querySelectorAll(".tab-btn").forEach((b) => {
          const on = b.dataset.tab === tab;
          b.classList.toggle("active", on);
          b.setAttribute("aria-selected", String(on));
        });
        $("panel-budget").hidden = tab !== "budget";
        $("panel-pr").hidden = tab !== "pr";
        if (state.data) {
          if (tab === "budget") renderBudgetExplorer();
          if (tab === "pr") renderPrCurve();
        }
      });
    });
  }

  function renderSplitSelector() {
    const wrap = $("split-control");
    wrap.innerHTML = state.manifest.splits
      .map(
        (s) =>
          `<button type="button" class="seg-btn${s.split === state.split ? " active" : ""}" aria-pressed="${s.split === state.split}" data-split="${esc(s.split)}">${esc(s.label)}</button>`
      )
      .join("");
    clearLoading(wrap);
    wrap.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => loadSplit(btn.dataset.split));
    });
  }

  function bandPath(x0, y0t, y0b, x1, y1t, y1b) {
    const cx = (x0 + x1) / 2;
    return `M ${x0},${y0t} C ${cx},${y0t} ${cx},${y1t} ${x1},${y1t} L ${x1},${y1b} C ${cx},${y1b} ${cx},${y0b} ${x0},${y0b} Z`;
  }

  function rectOverlapArea(a, b) {
    const xOverlap = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
    const yOverlap = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
    return xOverlap * yOverlap;
  }

  function hideSankeyTooltip() {
    const tip = $("sankey-tooltip");
    if (tip) {
      tip.classList.remove("visible");
      tip.setAttribute("aria-hidden", "true");
    }
    const mount = $("sankey-mount");
    if (mount) {
      mount.querySelectorAll(".hover-target.active").forEach((t) => t.classList.remove("active"));
    }
    sankeyState.activeKey = null;
    sankeyState.pinnedByTap = false;
  }

  function placeSankeyTooltip(anchorX, anchorY, targetEl) {
    const tip = $("sankey-tooltip");
    const svg = $("sankey-mount")?.querySelector("svg");
    if (!tip) return;

    const gap = 14;
    const edge = 8;
    const pad = 6;
    const tw = tip.offsetWidth;
    const th = tip.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    const labelRects = svg
      ? Array.from(svg.querySelectorAll(".node-label")).map((el) => {
          const r = el.getBoundingClientRect();
          return { left: r.left - pad, right: r.right + pad, top: r.top - pad, bottom: r.bottom + pad };
        })
      : [];

    const clampPos = (left, top) => ({
      left: Math.max(edge, Math.min(left, vw - tw - edge)),
      top: Math.max(edge, Math.min(top, vh - th - edge)),
    });

    const targetRect = targetEl ? targetEl.getBoundingClientRect() : null;
    const rawCandidates = [
      { left: anchorX + gap, top: anchorY - th - gap },
      { left: anchorX - tw - gap, top: anchorY - th - gap },
      { left: anchorX + gap, top: anchorY + gap },
      { left: anchorX - tw - gap, top: anchorY + gap },
    ];

    if (targetRect) {
      const cx = targetRect.left + targetRect.width / 2;
      rawCandidates.push(
        { left: cx - tw / 2, top: targetRect.top - th - gap },
        { left: cx - tw / 2, top: targetRect.bottom + gap },
        { left: targetRect.right + gap, top: targetRect.top + targetRect.height / 2 - th / 2 },
        { left: targetRect.left - tw - gap, top: targetRect.top + targetRect.height / 2 - th / 2 }
      );
    }

    let bestPos = clampPos(rawCandidates[0].left, rawCandidates[0].top);
    let bestScore = Infinity;

    for (const cand of rawCandidates) {
      const pos = clampPos(cand.left, cand.top);
      const box = { left: pos.left, top: pos.top, right: pos.left + tw, bottom: pos.top + th };
      const overlap = labelRects.reduce((sum, lr) => sum + rectOverlapArea(box, lr), 0);
      const dist = Math.hypot(pos.left + tw / 2 - anchorX, pos.top + th / 2 - anchorY);
      const score = overlap * 1000 + dist;
      if (score < bestScore) {
        bestScore = score;
        bestPos = pos;
      }
    }

    const checkBox = { left: bestPos.left, top: bestPos.top, right: bestPos.left + tw, bottom: bestPos.top + th };
    const hitLabels = labelRects.filter((lr) => rectOverlapArea(checkBox, lr) > 0);
    if (hitLabels.length > 0) {
      const minTop = Math.min(...hitLabels.map((lr) => lr.top));
      const maxBottom = Math.max(...hitLabels.map((lr) => lr.bottom));
      const aboveTop = minTop - th - 4;
      const belowTop = maxBottom + 4;
      if (aboveTop >= edge) {
        bestPos.top = aboveTop;
      } else if (belowTop + th <= vh - edge) {
        bestPos.top = belowTop;
      }
    }

    tip.style.left = `${bestPos.left}px`;
    tip.style.top = `${bestPos.top}px`;
  }

  function showSankeyTooltip(el, anchorX, anchorY, pinned = false) {
    const tip = $("sankey-tooltip");
    const mount = $("sankey-mount");
    if (!tip || !mount || !el) return;

    mount.querySelectorAll(".hover-target.active").forEach((t) => {
      if (t !== el) t.classList.remove("active");
    });

    const key = el.dataset.key;
    tip.innerHTML = sankeyState.tooltips[key] || "";
    tip.classList.add("visible");
    tip.setAttribute("aria-hidden", "false");
    el.classList.add("active");
    sankeyState.activeKey = key;
    sankeyState.pinnedByTap = pinned;
    placeSankeyTooltip(anchorX, anchorY, el);
  }

  function bindGlobalSankeyDismissal() {
    if (sankeyState.globalBound) return;
    sankeyState.globalBound = true;

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && sankeyState.activeKey) {
        hideSankeyTooltip();
      }
    });

    document.addEventListener("pointerdown", (e) => {
      if (!sankeyState.activeKey) return;
      if (!e.target.closest || !e.target.closest("#sankey-mount .hover-target")) {
        hideSankeyTooltip();
      }
    });
  }

  // 01. Data Setup Sankey
  function renderSankey(sk) {
    hideSankeyTooltip();
    bindGlobalSankeyDismissal();

    const poolH = 124;
    const heldH = 46;
    const entireH = poolH + heldH;
    const labeledRatio = sk.pool_rows > 0 ? sk.labeled_rows / sk.pool_rows : 0.01;
    const labeledH = labeledRatio < 0.05 ? 22 : 30;
    const entireY = 56;
    const heldY = 18;
    const trainY = 142;
    const labeledY = 114;
    const unlabeledY = 192;
    const unlabeledH = poolH - labeledH;

    sankeyState.tooltips = {
      node_entire: `<b>Raw Dataset</b><br>${fmtInt(sk.total_rows)} transactions<br>(${sk.total_fraud_pct.toFixed(2)}% fraud)`,
      node_train: "<b>Training Data</b>",
      node_held: "<b>Testing Data</b>",
      link_train: `<b>Volume:</b> ${fmtInt(sk.pool_rows)} transactions (${sk.pool_pct.toFixed(2)}% fraud)`,
      link_held: `<b>Volume:</b> ${fmtInt(sk.held_rows)} transactions (${sk.held_pct.toFixed(2)}% fraud)`,
      link_labeled: `<b>Volume:</b> ${fmtInt(sk.labeled_rows)} transactions (${sk.labeled_pct.toFixed(2)}% fraud)`,
      link_unlabeled: `<b>Volume:</b> ${fmtInt(sk.unlabeled_rows)} transactions<br>(fraud label-stripped for SSL)`,
    };

    const mount = $("sankey-mount");
    mount.innerHTML = `
      <div class="sankey-desktop">
        <svg viewBox="0 0 980 326" preserveAspectRatio="xMidYMid meet" role="img" aria-label="Dataset split flow diagram">
          <path class="hover-target" tabindex="0" data-key="link_held" d="${bandPath(123, entireY, entireY + heldH, 482, heldY, heldY + heldH)}" fill="${COLORS.slateDark}" fill-opacity="0.28" stroke="${COLORS.slateDark}" stroke-width="2" stroke-dasharray="6 4" stroke-opacity="0.95" />
          <path class="hover-target" tabindex="0" data-key="link_train" d="${bandPath(123, entireY + heldH, entireY + entireH, 482, trainY, trainY + poolH)}" fill="${COLORS.slate}" fill-opacity="0.38" stroke="${COLORS.slate}" stroke-width="1" stroke-opacity="0.52" />
          <path class="hover-target" tabindex="0" data-key="link_labeled" d="${bandPath(500, trainY, trainY + labeledH, 859, labeledY, labeledY + labeledH)}" fill="${COLORS.blue}" fill-opacity="0.40" stroke="${COLORS.blue}" stroke-width="1.1" stroke-opacity="0.62" />
          <path class="hover-target" tabindex="0" data-key="link_unlabeled" d="${bandPath(500, trainY + labeledH, trainY + poolH, 859, unlabeledY, unlabeledY + unlabeledH)}" fill="${COLORS.amber}" fill-opacity="0.38" stroke="${COLORS.amber}" stroke-width="1" stroke-opacity="0.52" />
          <rect class="hover-target" tabindex="0" data-key="node_entire" x="105" y="${entireY}" width="18" height="${entireH}" rx="3" fill="${COLORS.ink}" />
          <rect class="hover-target" tabindex="0" data-key="node_held" x="482" y="${heldY}" width="18" height="${heldH}" rx="3" fill="${COLORS.slateDark}" stroke="${COLORS.slateDark}" stroke-width="1.5" stroke-dasharray="4 2" />
          <rect class="hover-target" tabindex="0" data-key="node_train" x="482" y="${trainY}" width="18" height="${poolH}" rx="3" fill="${COLORS.slate}" />
          <rect x="859" y="${labeledY}" width="18" height="${labeledH}" rx="3" fill="${COLORS.blue}" />
          <rect x="859" y="${unlabeledY}" width="18" height="${unlabeledH}" rx="3" fill="${COLORS.amber}" />
          <text class="node-label" x="114" y="${entireY + entireH + 22}">Entire Dataset</text>
          <text class="node-label" x="491" y="${heldY + heldH + 20}">Held-Out Set (Future)</text>
          <text class="node-label" x="491" y="${trainY + poolH + 22}">Training Set (Historical Pool)</text>
          <text class="node-label" x="868" y="${labeledY + labeledH + 20}">Labeled Set</text>
          <text class="node-label" x="868" y="${unlabeledY + unlabeledH + 18}">Unlabeled Set</text>
        </svg>
      </div>
      <div class="sankey-mobile">
        <div class="sm-card sm-card-ink"><div class="sm-title">Entire Dataset</div><div class="sm-stat">${fmtInt(sk.total_rows)} transactions (${sk.total_fraud_pct.toFixed(2)}% fraud)</div></div>
        <div class="sm-branch">
          <div class="sm-card sm-card-held"><div class="sm-title">Held-Out Set (Future)</div><div class="sm-stat">${fmtInt(sk.held_rows)} transactions (${sk.held_pct.toFixed(2)}% fraud)</div></div>
          <div class="sm-card"><div class="sm-title">Training Set (Historical Pool)</div><div class="sm-stat">${fmtInt(sk.pool_rows)} transactions (${sk.pool_pct.toFixed(2)}% fraud)</div></div>
          <div class="sm-branch">
            <div class="sm-card sm-card-labeled"><div class="sm-title">Labeled Set</div><div class="sm-stat">${fmtInt(sk.labeled_rows)} transactions (${sk.labeled_pct.toFixed(2)}% fraud)</div></div>
            <div class="sm-card sm-card-unlabeled"><div class="sm-title">Unlabeled Set</div><div class="sm-stat">${fmtInt(sk.unlabeled_rows)} transactions (fraud label-stripped for SSL)</div></div>
          </div>
        </div>
      </div>`;
    clearLoading(mount);

    let lastPointerType = "mouse";

    mount.querySelectorAll(".hover-target").forEach((el) => {
      el.addEventListener("pointerdown", (e) => {
        lastPointerType = e.pointerType || "mouse";
      });

      el.addEventListener("mouseenter", (e) => {
        if (lastPointerType === "touch" || sankeyState.pinnedByTap) return;
        showSankeyTooltip(el, e.clientX, e.clientY, false);
      });

      el.addEventListener("mousemove", (e) => {
        if (lastPointerType === "touch" || sankeyState.pinnedByTap) return;
        placeSankeyTooltip(e.clientX, e.clientY, el);
      });

      el.addEventListener("mouseleave", () => {
        if (sankeyState.pinnedByTap) return;
        hideSankeyTooltip();
      });

      el.addEventListener("click", (e) => {
        e.stopPropagation();
        const key = el.dataset.key;
        if (sankeyState.pinnedByTap && sankeyState.activeKey === key) {
          hideSankeyTooltip();
          return;
        }
        const rect = el.getBoundingClientRect();
        const anchorX = e.clientX || rect.left + rect.width / 2;
        const anchorY = e.clientY || rect.top + rect.height / 2;
        showSankeyTooltip(el, anchorX, anchorY, true);
      });

      el.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
          e.preventDefault();
          const key = el.dataset.key;
          if (sankeyState.pinnedByTap && sankeyState.activeKey === key) {
            hideSankeyTooltip();
            return;
          }
          const r = el.getBoundingClientRect();
          showSankeyTooltip(el, r.left + r.width / 2, r.top + r.height / 2, true);
        }
      });

      el.addEventListener("focus", () => {
        if (sankeyState.pinnedByTap) return;
        const r = el.getBoundingClientRect();
        showSankeyTooltip(el, r.left + r.width / 2, r.top + r.height / 2, false);
      });

      el.addEventListener("blur", () => {
        if (!sankeyState.pinnedByTap) hideSankeyTooltip();
      });
    });
  }

  // 02. Program Search
  function renderProgramSearch(ps) {
    const guideStack = $("guide-stack");
    guideStack.innerHTML = `
      <div class="guide-item guide-item-noisy">
        <div class="guide-title">Feedback Guide 1: Noisy Validation</div>
        <div class="guide-desc">5-fold cross-validation on the labeled set.</div>
      </div>
      <div class="guide-item guide-item-unsup">
        <div class="guide-title">Feedback Guide 2: Unsupervised Metrics</div>
        <div class="guide-desc">Label-free cluster math computed on the unlabeled set.</div>
      </div>`;
    clearLoading(guideStack);

    const maxCount = Math.max(1, ...ps.noisy_counts, ...ps.unsup_counts);
    const layout = editorialLayout({
      height: CHART_HEIGHT_PAIRED,
      hasLegend: true,
      bottomMargin: 44,
      leftMargin: 56,
      rightMargin: 16,
    });
    layout.barmode = "group";
    layout.bargap = 0.48;
    layout.bargroupgap = 0.18;
    layout.yaxis.title = { ...layout.yaxis.title, text: "Valid Models Designed" };
    layout.yaxis.range = [0, maxCount * 1.25];
    layout.yaxis.tickformat = ",d";
    layout.xaxis.title = { ...layout.xaxis.title, text: "Agent Learning Type" };
    if (maxCount <= 20) layout.yaxis.dtick = 2;

    const chartEl = $("chart-search");
    clearLoading(chartEl);
    Plotly.newPlot(
      chartEl,
      [
        {
          type: "bar",
          x: ps.groups,
          y: ps.noisy_counts,
          name: "Noisy Validation",
          width: 0.24,
          marker: { color: COLORS.blue, line: { color: COLORS.white, width: 0.8 } },
          text: ps.noisy_counts,
          textposition: "outside",
          textfont: { family: FONT, size: 12, color: COLORS.ink },
          cliponaxis: false,
          hovertemplate: "<b>%{x}</b><br>Noisy Validation: %{y} Models<extra></extra>",
        },
        {
          type: "bar",
          x: ps.groups,
          y: ps.unsup_counts,
          name: "Unsupervised Metrics",
          width: 0.24,
          marker: { color: COLORS.amber, line: { color: COLORS.white, width: 0.8 } },
          text: ps.unsup_counts,
          textposition: "outside",
          textfont: { family: FONT, size: 12, color: COLORS.ink },
          cliponaxis: false,
          hovertemplate: "<b>%{x}</b><br>Unsupervised Metrics: %{y} Models<extra></extra>",
        },
      ],
      layout,
      PLOTLY_CFG
    );
  }

  // 04. Method Comparison
  function renderMethodComparison(regretRows, meta) {
    const plot = [...regretRows].sort((a, b) => b.selection_regret - a.selection_regret);
    const minVal = Math.min(...plot.map((r) => r.selection_regret));
    const maxVal = Math.max(...plot.map((r) => r.selection_regret));
    const xUpper = Math.max(0.05, maxVal * 1.4);

    const unsupR = state.data.feedback_correlation?.unsup?.pearson_r;
    const isUnsupMisleading = unsupR != null && unsupR <= -0.3;

    const colors = [];
    const texts = [];
    const plainTexts = [];

    plot.forEach((r) => {
      const valStr = fmt4(r.selection_regret);
      const isBest = Math.abs(r.selection_regret - minVal) < 1e-6;
      const isBadUnsup =
        isUnsupMisleading && r.strategy === "Feedback Metric (Unsupervised)" && !isBest;
      if (isBest) {
        colors.push(COLORS.emerald);
        texts.push(` ${valStr} <i>(lowest regret, best pick!)</i>`);
        plainTexts.push(` ${valStr} (lowest regret, best pick!)`);
      } else if (isBadUnsup) {
        colors.push(COLORS.amber);
        texts.push(` ${valStr} (Misleading proxy)`);
        plainTexts.push(` ${valStr} (Misleading proxy)`);
      } else {
        colors.push(COLORS.slate);
        texts.push(` ${valStr}`);
        plainTexts.push(` ${valStr}`);
      }
    });

    // Compute dynamic rightMargin so outside bar annotations never clip past plot edge
    const chartEl = $("chart-method-comparison");
    const warmStartEl = $("warm-start-display");
    if (warmStartEl) {
      warmStartEl.innerHTML = `<b>Baseline Average Precision:</b> <span class="mono-num">${fmt4(meta.warm_start_score)}</span>`;
    }

    const oracleEl = $("best-oracle-display");
    if (oracleEl) {
      oracleEl.innerHTML = `<b>Best Oracle Score:</b> <span class="mono-num">${fmt4(meta.best_oracle_score)}</span>`;
    }

    const containerW = chartEl.getBoundingClientRect().width || 800;
    const estLeftMargin = isCompactViewport() ? 130 : 180;
    const estPlotW = Math.max(180, containerW - estLeftMargin - 40);
    let maxRightOverflow = 24;
    plot.forEach((r, idx) => {
      const barEndPx = (r.selection_regret / xUpper) * estPlotW;
      const labelPx = plainTexts[idx].length * 6.9 + 14;
      const overflow = barEndPx + labelPx - estPlotW;
      if (overflow > maxRightOverflow) maxRightOverflow = overflow;
    });
    const dynamicRightMargin = Math.round(Math.min(180, Math.max(36, maxRightOverflow + 16)));

    const layout = editorialLayout({
      height: CHART_HEIGHT_FULL,
      hasLegend: false,
      leftMargin: isCompactViewport() ? 120 : 156,
      rightMargin: dynamicRightMargin,
      bottomMargin: 46,
    });
    layout.bargap = 0.4;
    layout.xaxis.title = { ...layout.xaxis.title, text: "Selection Regret" };
    layout.xaxis.range = [0, xUpper];
    layout.xaxis.tickformat = ".2f";

    clearLoading(chartEl);
    Plotly.newPlot(
      chartEl,
      [
        {
          type: "bar",
          orientation: "h",
          x: plot.map((r) => r.selection_regret),
          y: plot.map((r) => r.strategy),
          customdata: plot.map((r) => r.selected_score),
          width: 0.62,
          marker: { color: colors, line: { color: COLORS.white, width: 0.8 } },
          text: texts,
          textposition: "outside",
          textfont: { family: FONT, size: 12, color: COLORS.ink },
          constraintext: "none",
          cliponaxis: false,
          hovertemplate:
            "<b>Selected Program Score:</b> %{customdata:.4f}<extra></extra>",
        },
      ],
      layout,
      PLOTLY_CFG
    );

    const calloutEl = $("key-finding-callout");
    if (calloutEl) {
      const section = calloutEl.closest(".case-section");
      const heading = section?.querySelector(".section-title");
      if (heading && calloutEl.previousElementSibling !== heading) {
        heading.insertAdjacentElement("afterend", calloutEl);
      }
      calloutEl.style.marginBottom = "1.15rem";

      const liftStr = meta.lift_pct != null ? `${meta.lift_pct >= 0 ? "+" : ""}${meta.lift_pct.toFixed(1)}%` : "N/A";
      calloutEl.innerHTML = takeawayCallout(
        "Key Insight",
        `Overall, the best Oracle model achieved a <span class="callout-metric">${liftStr}</span> gain in average precision over the baseline ` +
          `from <strong>${esc(meta.best_agent_type)}</strong>, guided by <strong>${esc(meta.best_feedback_type)}</strong> ` +
          `using <strong>${esc(meta.best_model_name)}</strong>.`
      );
    }
  }

  // 04. Budget Scaling Tab
  function renderBudgetExplorer() {
    const rows = state.data.budget_scaling;
    if (!rows.length) return;

    const slider = $("budget-slider");
    slider.min = "0";
    slider.max = String(rows.length - 1);
    slider.value = String(state.budgetIndex);
    syncSliderFill(slider);
    const cur = rows[state.budgetIndex];

    $("budget-min").textContent = `${rows[0].budget}`;
    $("budget-val").textContent = `${cur.budget} labels`;
    $("budget-max").textContent = `${rows[rows.length - 1].budget}`;

    // Compare winner at displayed precision; ties render neutral on both cards
    const activeRounded = Number(Number(cur.active_mean_regret).toFixed(4));
    const iidRounded = Number(Number(cur.iid_mean_regret).toFixed(4));
    const activeWins = activeRounded < iidRounded;
    const iidWins = iidRounded < activeRounded;

    const kpiWrap = $("budget-kpis");
    kpiWrap.innerHTML =
      kpiCard({
        label: "Active Selection Regret",
        value: fmt4(cur.active_mean_regret),
        sub: `Standard Deviation: <span class="mono-num">±${fmt4(cur.active_sd_regret)}</span>`,
        isWinner: activeWins,
      }) +
      kpiCard({
        label: "IID Selection Regret",
        value: fmt4(cur.iid_mean_regret),
        sub: `Standard Deviation: <span class="mono-num">±${fmt4(cur.iid_sd_regret)}</span>`,
        isWinner: iidWins,
      });
    clearLoading(kpiWrap);

    const xs = rows.map((r) => r.budget);
    const actM = rows.map((r) => r.active_mean_regret);
    const iidM = rows.map((r) => r.iid_mean_regret);
    const ceiling = Math.max(0.05, Math.max(...actM, ...iidM) * 1.38);
    const mid = (Math.min(...xs) + Math.max(...xs)) / 2;

    const layout = editorialLayout({ height: CHART_HEIGHT_FULL, hasLegend: true, bottomMargin: 46 });
    layout.xaxis.title = { ...layout.xaxis.title, text: "Labels" };
    layout.xaxis.tickvals = xs;
    layout.xaxis.tickformat = ",d";
    layout.yaxis.title = { ...layout.yaxis.title, text: "Selection Regret" };
    layout.yaxis.range = [0, ceiling];
    layout.yaxis.tickformat = ".2f";
    layout.shapes = [
      {
        type: "line",
        x0: cur.budget,
        x1: cur.budget,
        y0: 0,
        y1: 1,
        yref: "y domain",
        line: { width: 1.5, dash: "dot", color: COLORS.ink },
      },
    ];
    layout.annotations = [
      {
        x: cur.budget,
        y: 0.97,
        yref: "y domain",
        yanchor: "top",
        xanchor: cur.budget >= mid ? "right" : "left",
        xshift: cur.budget >= mid ? -6 : 6,
        text: "Budget",
        showarrow: false,
        bgcolor: COLORS.surface,
        bordercolor: COLORS.borderStrong,
        borderwidth: 1,
        borderpad: 4,
        font: { family: FONT, size: 12, color: COLORS.ink },
      },
    ];

    const chartEl = $("chart-budget-scaling");
    clearLoading(chartEl);
    Plotly.newPlot(
      chartEl,
      [
        {
          type: "scatter",
          mode: "lines+markers",
          x: xs,
          y: iidM,
          name: "IID Selection",
          line: BASELINE_LINE,
          marker: { size: 8, symbol: "circle", line: { color: COLORS.white, width: 1.3 } },
          hovertemplate: "<b>Budget: %{x} labels</b><br>IID Regret: %{y:.4f}<extra></extra>",
        },
        {
          type: "scatter",
          mode: "lines+markers",
          x: xs,
          y: actM,
          name: "Active Selection",
          line: { color: COLORS.emerald, width: 3.0, dash: "solid" },
          marker: { size: 9, symbol: "square", line: { color: COLORS.white, width: 1.3 } },
          hovertemplate: "<b>Budget: %{x} labels</b><br>Active Regret: %{y:.4f}<extra></extra>",
        },
      ],
      layout,
      PLOTLY_CFG
    );

    const fraudRatioStr =
      cur.iid_avg_fraud > 0 ? `${(cur.active_avg_fraud / cur.iid_avg_fraud).toFixed(2)}x vs. IID` : "N/A vs. IID";
    let budgetMsg;
    if (cur.active_mean_regret <= cur.iid_mean_regret) {
      const redPct =
        cur.iid_mean_regret > 0 ? (100.0 * (cur.iid_mean_regret - cur.active_mean_regret)) / cur.iid_mean_regret : 0.0;
      budgetMsg =
        `<strong>At ${cur.budget} transaction labels:</strong> Active Selection cuts Selection Regret by ` +
        `<span class="callout-metric">${redPct.toFixed(1)}%</span> while uncovering <span class="callout-metric">${cur.active_avg_fraud.toFixed(1)}</span> fraud cases (${fraudRatioStr}).`;
    } else {
      const incPct =
        cur.active_mean_regret > 0
          ? (100.0 * (cur.active_mean_regret - cur.iid_mean_regret)) / cur.active_mean_regret
          : 0.0;
      budgetMsg =
        `<strong>At ${cur.budget} labels:</strong> IID edges out Active Selection by ` +
        `<span class="callout-metric callout-metric--neutral">${incPct.toFixed(1)}%</span> lower regret, while Active uncovers <span class="callout-metric">${cur.active_avg_fraud.toFixed(1)}</span> fraud cases (${fraudRatioStr}).`;
    }
    $("budget-callout").innerHTML = takeawayCallout("Budget Impact", budgetMsg);
  }

  // 04. Precision-Recall Curve Tab
  function renderPrCurve() {
    const tracks = state.data.pr_curves || [];
    const chartEl = $("chart-pr-curve");
    if (!tracks.length) {
      $("track-radios").innerHTML =
        "<span>Held-out prediction arrays are not available in this bundle to draw Precision-Recall curves.</span>";
      chartEl.innerHTML = "";
      clearLoading(chartEl);
      return;
    }
    if (!tracks.some((t) => t.track === state.track)) state.track = tracks[0].track;

    $("track-radios").innerHTML = tracks
      .map((t) => {
        const modelName = t.as_label || t.option_label;
        const metaLine = [getAgentType(t.track), getFeedbackType(t.track)].filter(Boolean).join(" · ");
        return (
          `<label class="radio-opt">` +
          `<input type="radio" name="pr-track" value="${esc(t.track)}"${t.track === state.track ? " checked" : ""} />` +
          `<span class="radio-opt-text">` +
          `<span class="radio-opt-model">${esc(modelName)}</span>` +
          (metaLine ? `<span class="radio-opt-meta">${esc(metaLine)}</span>` : "") +
          `</span>` +
          `</label>`
        );
      })
      .join("");
    $("track-radios").querySelectorAll("input").forEach((inp) => {
      inp.addEventListener("change", () => {
        state.track = inp.value;
        renderPrCurve();
      });
    });

    const cur = tracks.find((t) => t.track === state.track);
    const traces = [];
    if (cur.warm) {
      traces.push({
        type: "scatter",
        mode: "lines",
        x: cur.warm.curve.recall_pct,
        y: cur.warm.curve.precision_pct,
        customdata: cur.warm.curve.thresholds,
        name: `Baseline (${fmt4(cur.warm.score)})`,
        line: BASELINE_LINE,
        hovertemplate: `<b>Baseline</b><br>${esc(cur.warm.label)}<br>Recall: %{x:.1f}%<br>Precision: %{y:.1f}%<br>Threshold: %{customdata:.4f}<extra></extra>`,
      });
    }

    const starCurve = cur.a_star_curve || cur.as_curve;
    traces.push({
      type: "scatter",
      mode: "lines",
      x: starCurve.recall_pct,
      y: starCurve.precision_pct,
      customdata: starCurve.thresholds,
      name: `Track Best Oracle (${fmt4(cur.a_star_score)})`,
      line: ORACLE_LINE,
      hovertemplate: `<b>Track Best Oracle</b><br>${esc(cur.a_star_label)}<br>Recall: %{x:.1f}%<br>Precision: %{y:.1f}%<br>Threshold: %{customdata:.4f}<extra></extra>`,
    });
    traces.push({
      type: "scatter",
      mode: "lines",
      x: cur.as_curve.recall_pct,
      y: cur.as_curve.precision_pct,
      customdata: cur.as_curve.thresholds,
      name: `Selection Winner (${fmt4(cur.as_score)})`,
      line: { color: COLORS.emerald, width: 3.0, dash: "solid" },
      hovertemplate: `<b>Selection Winner</b><br>${esc(cur.as_label)}<br>Recall: %{x:.1f}%<br>Precision: %{y:.1f}%<br>Threshold: %{customdata:.4f}<extra></extra>`,
    });

    const compact = isCompactViewport();
    const layout = editorialLayout({
      height: CHART_HEIGHT_FULL,
      hasLegend: true,
      topMargin: compact ? 86 : MARGIN_TOP_LEGEND,
      bottomMargin: 46,
      legendOrientation: compact ? "v" : "h",
    });
    layout.xaxis.title = { ...layout.xaxis.title, text: "Recall" };
    layout.xaxis.range = [0, 100];
    layout.xaxis.tickvals = [0, 20, 40, 60, 80, 100];
    layout.xaxis.tickformat = ".0f";
    layout.xaxis.ticksuffix = "%";
    layout.yaxis.title = { ...layout.yaxis.title, text: "Precision" };
    layout.yaxis.range = [0, 100];
    layout.yaxis.tickvals = [0, 20, 40, 60, 80, 100];
    layout.yaxis.tickformat = ".0f";
    layout.yaxis.ticksuffix = "%";

    clearLoading(chartEl);
    Plotly.newPlot(chartEl, traces, layout, PLOTLY_CFG);
  }

  function computeTrendline(points) {
    if (!points || points.length < 2) return null;
    const n = points.length;
    const meanX = points.reduce((s, p) => s + p.x, 0) / n;
    const meanY = points.reduce((s, p) => s + p.y, 0) / n;
    let num = 0;
    let den = 0;
    let minX = points[0].x;
    let maxX = points[0].x;
    for (const p of points) {
      const dx = p.x - meanX;
      num += dx * (p.y - meanY);
      den += dx * dx;
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
    }
    if (den <= 1e-12) return null;
    const slope = num / den;
    const intercept = meanY - slope * meanX;
    return { x: [minX, maxX], y: [slope * minX + intercept, slope * maxX + intercept] };
  }

  // 04. Feedback Correlation Scatter Plots
  function renderCorrelation(fc) {
    const allY = [...fc.noisy.points.map((p) => p.y), ...fc.unsup.points.map((p) => p.y)].filter((v) =>
      Number.isFinite(v)
    );
    const yMin = allY.length ? Math.min(...allY) : 0.0;
    const yMax = allY.length ? Math.max(...allY) : 0.5;
    const ySpan = Math.max(0.05, yMax - yMin);
    const yRange = [Math.max(0.0, yMin - 0.18 * ySpan), yMax + 0.24 * ySpan];
    const compact = isCompactViewport();

    const draw = (elId, titleId, block, color, symbol, isRightPlot) => {
      $(titleId).textContent =
        block.pearson_r != null
          ? `${block.name} (r = ${block.pearson_r >= 0 ? "+" : ""}${block.pearson_r.toFixed(4)}, ${block.guide_label})`
          : `${block.name} (${block.guide_label})`;

      const traces = [
        {
          type: "scatter",
          mode: "markers",
          x: block.points.map((p) => p.x),
          y: block.points.map((p) => p.y),
          customdata: block.points.map((p) => [p.agent, p.label]),
          marker: { size: 11, symbol, color, opacity: 0.84, line: { width: 1.4, color: COLORS.white } },
          showlegend: false,
          hovertemplate:
            "<b>%{customdata[0]}</b><br>%{customdata[1]}<br>Proxy Score: %{x:.4f}<br>Oracle Score: %{y:.4f}<extra></extra>",
        },
      ];
      const trend = block.trendline || computeTrendline(block.points);
      if (trend) {
        traces.push({
          type: "scatter",
          mode: "lines",
          x: trend.x,
          y: trend.y,
          line: { color: COLORS.trend, width: 1.8, dash: "dash" },
          showlegend: false,
          hoverinfo: "skip",
        });
      }

      const layout = editorialLayout({
        height: CHART_HEIGHT_PAIRED,
        hasLegend: false,
        bottomMargin: 46,
        leftMargin: 56,
        rightMargin: 14,
      });
      layout.xaxis.title = { ...layout.xaxis.title, text: "Proxy Score" };
      layout.xaxis.tickformat = ".2f";
      layout.yaxis.title = { ...layout.yaxis.title, text: "Oracle Score" };
      layout.yaxis.range = yRange;
      layout.yaxis.tickformat = ".2f";
      layout.yaxis.showticklabels = true;

      const chartEl = $(elId);
      clearLoading(chartEl);
      Plotly.newPlot(chartEl, traces, layout, PLOTLY_CFG);
    };

    draw("chart-corr-noisy", "title-corr-noisy", fc.noisy, COLORS.blue, "circle", false);
    draw("chart-corr-unsup", "title-corr-unsup", fc.unsup, COLORS.amber, "diamond", true);
  }

  // 05. Use-Case: Daily Team Impact
  function renderDailyImpact() {
    const di = state.data.daily_impact;
    const opsKpis = $("ops-kpis");
    const recEl = $("chart-ops-recall");
    const preEl = $("chart-ops-precision");
    syncSliderFill($("capacity-slider"));

    if (!di) {
      $("capacity-note").textContent = "Prediction arrays for the Held-Out Set are not available in this bundle.";
      opsKpis.innerHTML = "";
      recEl.innerHTML = "";
      preEl.innerHTML = "";
      $("ops-callout").innerHTML = "";
      [opsKpis, recEl, preEl].forEach(clearLoading);
      return;
    }

    $("capacity-val").textContent = `${state.capacityPct}%`;
    const strategyNote = di.selected_strategy ? ` via ${esc(di.selected_strategy)}` : "";
    $("capacity-note").innerHTML =
      `<strong>Model:</strong> ${esc(di.selected_label)}${strategyNote} &nbsp;&middot;&nbsp; <strong>Prediction Mode:</strong> 3-Seed Average`;

    const curS = di.selected_curve.find((r) => r.capacity_pct === state.capacityPct);
    const curB = di.warm_curve.find((r) => r.capacity_pct === state.capacityPct);
    const r1 = (v) => Number(Number(v).toFixed(1));
    const diffR = Number((r1(curS.fraud_recall_pct) - r1(curB.fraud_recall_pct)).toFixed(1));
    const diffP = Number((r1(curS.true_fraud_pct) - r1(curB.true_fraud_pct)).toFixed(1));

    opsKpis.innerHTML =
      kpiCard({
        label: `Recall@${state.capacityPct}`,
        value: `${curS.fraud_recall_pct.toFixed(1)}%`,
        sub: `<span class="mono-num">${diffR >= 0 ? "+" : ""}${diffR.toFixed(1)}</span> pp vs. baseline (<span class="mono-num">${curB.fraud_recall_pct.toFixed(1)}%</span>)`,
      }) +
      kpiCard({
        label: `Precision@${state.capacityPct}`,
        value: `${curS.true_fraud_pct.toFixed(1)}%`,
        sub: `<span class="mono-num">${diffP >= 0 ? "+" : ""}${diffP.toFixed(1)}</span> pp vs. baseline (<span class="mono-num">${curB.true_fraud_pct.toFixed(1)}%</span>)`,
      });
    clearLoading(opsKpis);

    const caps = di.selected_curve.map((r) => r.capacity_pct);
    const midCap = (Math.min(...caps) + Math.max(...caps)) / 2;

    const drawOps = (el, key, label, tooltipMetric) => {
      const yMax = Math.max(...di.selected_curve.map((r) => r[key]), ...di.warm_curve.map((r) => r[key]));
      const yCeil = Math.min(114, Math.max(10, yMax * 1.35));
      const layout = editorialLayout({
        height: CHART_HEIGHT_PAIRED,
        hasLegend: true,
        bottomMargin: 46,
        leftMargin: 52,
        rightMargin: 12,
      });
      layout.xaxis.title = { ...layout.xaxis.title, text: "Review Capacity" };
      layout.xaxis.tickvals = caps;
      layout.xaxis.tickformat = ".0f";
      layout.xaxis.ticksuffix = "%";
      layout.yaxis.title = { ...layout.yaxis.title, text: label };
      layout.yaxis.range = [0, yCeil];
      layout.yaxis.tickformat = ".0f";
      layout.yaxis.ticksuffix = "%";
      layout.shapes = [
        {
          type: "line",
          x0: state.capacityPct,
          x1: state.capacityPct,
          y0: 0,
          y1: 1,
          yref: "y domain",
          line: { width: 1.5, dash: "dot", color: COLORS.ink },
        },
      ];
      layout.annotations = [
        {
          x: state.capacityPct,
          y: 0.97,
          yref: "y domain",
          yanchor: "top",
          xanchor: state.capacityPct >= midCap ? "right" : "left",
          xshift: state.capacityPct >= midCap ? -6 : 6,
          text: `${state.capacityPct}%`,
          showarrow: false,
          bgcolor: COLORS.surface,
          bordercolor: COLORS.borderStrong,
          borderwidth: 1,
          borderpad: 4,
          font: { family: FONT, size: 12, color: COLORS.ink },
        },
      ];

      clearLoading(el);
      Plotly.newPlot(
        el,
        [
          {
            type: "scatter",
            mode: "lines+markers",
            x: di.warm_curve.map((r) => r.capacity_pct),
            y: di.warm_curve.map((r) => r[key]),
            customdata: di.warm_curve.map((r) => r.flagged_rows),
            name: "Baseline",
            line: BASELINE_LINE,
            marker: { size: 8, symbol: "circle", line: { color: COLORS.white, width: 1.3 } },
            hovertemplate: `<b>Capacity:</b> %{x} (%{customdata:,} alerts)<br><b>${tooltipMetric}:</b> %{y:.1f}%<extra></extra>`,
          },
          {
            type: "scatter",
            mode: "lines+markers",
            x: di.selected_curve.map((r) => r.capacity_pct),
            y: di.selected_curve.map((r) => r[key]),
            customdata: di.selected_curve.map((r) => r.flagged_rows),
            name: "Best Selected Model",
            line: { color: COLORS.emerald, width: 3.0, dash: "solid" },
            marker: { size: 9, symbol: "square", line: { color: COLORS.white, width: 1.3 } },
            hovertemplate: `<b>Capacity:</b> %{x} (%{customdata:,} alerts)<br><b>${tooltipMetric}:</b> %{y:.1f}%<extra></extra>`,
          },
        ],
        layout,
        PLOTLY_CFG
      );
    };

    drawOps(recEl, "fraud_recall_pct", "Recall@k", "Recall");
    drawOps(preEl, "true_fraud_pct", "Precision@k", "Precision");

    $("ops-callout").innerHTML = takeawayCallout(
      "Operational Takeaway",
      `At <strong>${state.capacityPct}%</strong> transaction review capacity for <strong>${fmtInt(curS.flagged_rows)}</strong> alerts, Recall is ` +
        `<span class="callout-metric">${curS.fraud_recall_pct.toFixed(1)}%</span> and Precision is <span class="callout-metric">${curS.true_fraud_pct.toFixed(1)}%</span>.`
    );
  }

  function bindResponsiveChartUpdates() {
    const handleBreakpointChange = () => {
      if (!state.data) return;
      const compact = isCompactViewport();

      // Update PR curve legend orientation when active
      if (state.activeTab === "pr") {
        const prEl = $("chart-pr-curve");
        if (prEl && prEl.data) {
          Plotly.relayout(prEl, {
            "legend.orientation": compact ? "v" : "h",
            "legend.y": compact ? 1.03 : 1.04,
            "margin.t": compact ? 86 : MARGIN_TOP_LEGEND,
          });
        }
      }

      // Recompute dynamic right margin for Method Comparison bars
      renderMethodComparison(state.data.regret, state.data.meta);
    };

    if (COMPACT_MEDIA.addEventListener) {
      COMPACT_MEDIA.addEventListener("change", handleBreakpointChange);
    } else if (COMPACT_MEDIA.addListener) {
      COMPACT_MEDIA.addListener(handleBreakpointChange);
    }
  }

  function renderAll() {
    const { meta, sankey, program_search, regret, feedback_correlation, daily_impact } = state.data;

    const bestPrec = getBestPrecisionPoint(daily_impact?.selected_curve);
    const selectedAgent = getAgentType(daily_impact?.selected_program);
    const bestPrecText = bestPrec ? `${bestPrec.precision.toFixed(1)}%` : "N/A";
    const bestPrecSub = bestPrec
      ? `At k=${bestPrec.capacityPct}%${selectedAgent ? ` (${esc(selectedAgent)})` : ""}`
      : "Unavailable in bundle";
    const multText = meta.max_fraud_mult != null ? `${meta.max_fraud_mult.toFixed(2)}x` : "N/A";

    const heroKpis = $("hero-kpis");
    heroKpis.innerHTML =
      kpiCard({ label: "Valid models", value: fmtInt(meta.valid_models), sub: "Designed and evaluated by agents" }) +
      kpiCard({ label: "Best Precision", value: bestPrecText, sub: bestPrecSub }) +
      kpiCard({ label: "Peak fraud caught", value: multText, sub: "Active vs. random (IID) selection" });
    clearLoading(heroKpis);

    $("data-setup-caption").innerHTML =
      `Time-ordered splits across 3 random seeds prevent future data leakage. Only ${sankey.total_fraud_pct.toFixed(2)}% of all ${fmtInt(sankey.total_rows)} transactions are fraud (${fmtInt(sankey.total_fraud)} cases), ` +
      `so models are scored on average precision (PR-AUC) rather than ROC-AUC due to the class imbalance.<br><br><em>Hover or tap for descriptive statistics.</em>`;

    const wsClause = meta.warm_start_name ? ` (<i>${esc(meta.warm_start_name)}</i>)` : "";
    $("program-search-caption").innerHTML =
      `Starting from a warm-start <b>supervised baseline${wsClause}</b>, the AI agent builds valid Python programs using four operations in a Greedy Search loop: drafting a script, checking its score, and refining only the highest-scoring candidate.`;
    $("selection-caption").textContent =
      `Choosing 1 production model from the ${fmtInt(meta.valid_models)} candidates using four selection strategies.`;

    renderSplitSelector();
    renderSankey(sankey);
    renderProgramSearch(program_search);
    renderMethodComparison(regret, meta);
    if (state.activeTab === "budget") renderBudgetExplorer();
    if (state.activeTab === "pr") renderPrCurve();
    renderCorrelation(feedback_correlation);
    renderDailyImpact();
  }

  async function loadSplit(split) {
    const entry = state.manifest.splits.find((s) => s.split === split);
    if (!entry) return;
    if (!state.cache[split]) {
      const res = await fetch(`data/${entry.file}`);
      if (!res.ok) throw new Error(`Failed to load data/${entry.file} (${res.status})`);
      state.cache[split] = await res.json();
    }
    state.split = split;
    state.data = state.cache[split];
    const b25Idx = state.data.budget_scaling.findIndex((r) => r.budget === 25);
    state.budgetIndex = b25Idx >= 0 ? b25Idx : 0;
    state.track = state.data.pr_curves?.[0]?.track || null;
    renderAll();
  }

  async function init() {
    applyLinks();
    bindStickyNav();
    bindTabs();
    bindResponsiveChartUpdates();

    const budgetSlider = $("budget-slider");
    const capacitySlider = $("capacity-slider");
    syncSliderFill(budgetSlider);
    syncSliderFill(capacitySlider);

    budgetSlider.addEventListener("input", (e) => {
      state.budgetIndex = Number(e.target.value);
      syncSliderFill(budgetSlider);
      if (state.data) renderBudgetExplorer();
    });
    capacitySlider.addEventListener("input", (e) => {
      state.capacityPct = Number(e.target.value);
      syncSliderFill(capacitySlider);
      if (state.data) renderDailyImpact();
    });

    try {
      const [res] = await Promise.all([fetch("data/manifest.json"), waitForFonts(1500)]);
      if (!res.ok) throw new Error(`Failed to load data/manifest.json (${res.status})`);
      state.manifest = await res.json();
      await loadSplit(state.manifest.splits[0].split);
    } catch (err) {
      showError(`Could not load precomputed site data. Run this folder through a local HTTP server. (${err.message})`);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
