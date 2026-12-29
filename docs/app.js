(() => {
  "use strict";

  const DEFAULT_FRAME_COLORS = {
    1: { bg: "#FFFFFF", fg: "#1C1917", border: "#D6D3D1" },
    2: { bg: "#1F2937", fg: "#FFFFFF", border: "#1F2937" },
    3: { bg: "#DC2626", fg: "#FFFFFF", border: "#DC2626" },
    4: { bg: "#2563EB", fg: "#FFFFFF", border: "#2563EB" },
    5: { bg: "#EAB308", fg: "#1C1917", border: "#CA8A04" },
    6: { bg: "#16A34A", fg: "#FFFFFF", border: "#16A34A" },
    7: { bg: "#EA580C", fg: "#FFFFFF", border: "#EA580C" },
    8: { bg: "#EC4899", fg: "#FFFFFF", border: "#EC4899" },
  };

  let state = {
    latestData: null,
    data: null,
    activeDate: "",
    dayCache: {},
    selectedVenue: "ALL",
    buyOnly: false,
  };

  function esc(val) {
    return String(val ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatYen(amount) {
    const n = Number(amount || 0);
    return `¥${n.toLocaleString("ja-JP")}`;
  }

  function formatSignedYen(amount) {
    const n = Number(amount || 0);
    const sign = n > 0 ? "+" : n < 0 ? "-" : "";
    return `${sign}¥${Math.abs(n).toLocaleString("ja-JP")}`;
  }

  function formatDateJP(ymd) {
    if (!ymd || ymd.length !== 8) return "—";
    return `${ymd.slice(0, 4)}/${ymd.slice(4, 6)}/${ymd.slice(6, 8)}`;
  }

  function frameChip(horseNo, frameNo, frameColors) {
    const palette = (frameColors && frameColors[String(frameNo)]) || DEFAULT_FRAME_COLORS[frameNo] || DEFAULT_FRAME_COLORS[1];
    return `<span class="horse-chip" style="background:${esc(palette.bg)};color:${esc(palette.fg)};border:1px solid ${esc(palette.border)};">${esc(horseNo)}</span>`;
  }

  function setupTabs() {
    const tabs = Array.from(document.querySelectorAll(".tab-btn"));
    const panels = Array.from(document.querySelectorAll(".tab-panel"));
    tabs.forEach((btn) => {
      btn.addEventListener("click", () => {
        const targetId = btn.getAttribute("aria-controls");
        tabs.forEach((t) => {
          const active = t === btn;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", String(active));
        });
        panels.forEach((p) => {
          p.classList.toggle("hidden", p.id !== targetId);
        });
      });
    });
  }

  function getLatestDate(data) {
    const pred = (data && data.predictions) || {};
    return pred.race_date || (data && data.results && data.results.race_date) || "";
  }

  function renderDateSelector(data) {
    const sel = document.getElementById("date-selector");
    if (!sel) return;
    const latestDate = getLatestDate(state.latestData || data);
    let summaries = Array.isArray(data.date_summaries) && data.date_summaries.length
      ? data.date_summaries
      : (data.dates || []).map((d) => ({ race_date: d, phase: "", race_count: 0, has_results: false, has_win5: false }));

    if (summaries.length === 0 && latestDate) {
      summaries = [{ race_date: latestDate, phase: "", race_count: 0, has_results: false, has_win5: false }];
    }

    sel.innerHTML = summaries
      .map((s) => {
        const ymd = s.race_date || "";
        const tags = [];
        if (s.has_results) {
          tags.push("結果済");
        } else if (s.phase === "morning") {
          tags.push("当日朝");
        } else if (s.phase === "eve") {
          tags.push("前日");
        }
        if (s.race_count > 0) tags.push(`${s.race_count}R`);
        const suffix = tags.length ? `（${tags.join("・")}）` : "";
        const latestTag = ymd && ymd === latestDate ? " [最新]" : "";
        return `<option value="${esc(ymd)}">${esc(formatDateJP(ymd))}${esc(suffix)}${esc(latestTag)}</option>`;
      })
      .join("");

    if (state.activeDate) {
      sel.value = state.activeDate;
    }
  }

  async function switchRaceDate(ymd) {
    if (!state.latestData || !ymd) return;
    const latestDate = getLatestDate(state.latestData);
    const sel = document.getElementById("date-selector");

    if (ymd === latestDate) {
      state.data = state.latestData;
      state.activeDate = ymd;
      state.selectedVenue = "ALL";
      if (sel) sel.value = ymd;
      renderHeader(state.data);
      renderRaces();
      renderWin5();
      renderResultsAndLearning();
      return;
    }

    try {
      let daySnap = state.dayCache[ymd];
      if (!daySnap) {
        const resp = await fetch(`./data/history/${encodeURIComponent(ymd)}.json?t=${Date.now()}`, { cache: "no-store" });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        daySnap = await resp.json();
        state.dayCache[ymd] = daySnap;
      }
      state.data = Object.assign({}, state.latestData, {
        is_sample: Boolean(daySnap.is_sample || state.latestData.is_sample),
        predictions: daySnap.predictions || { race_date: ymd, phase: "eve", is_sample: Boolean(daySnap.is_sample), races: [] },
        win5: daySnap.win5 || null,
        results: daySnap.results || null,
      });
      state.activeDate = ymd;
      state.selectedVenue = "ALL";
      if (sel) sel.value = ymd;
      renderHeader(state.data);
      renderRaces();
      renderWin5();
      renderResultsAndLearning();
    } catch (err) {
      console.error("Failed to load history snapshot for", ymd, err);
      if (sel) sel.value = state.activeDate;
      alert(`${formatDateJP(ymd)} の履歴データの読み込みに失敗しました。`);
    }
  }

  function renderHeader(data) {
    const pred = data.predictions || {};
    const raceDate = pred.race_date || (data.results && data.results.race_date) || "";
    const metaDateEl = document.getElementById("meta-date");
    if (metaDateEl) {
      metaDateEl.textContent = `開催日: ${formatDateJP(raceDate)}`;
    }
    renderDateSelector(state.latestData || data);

    const phaseMap = {
      eve: "前日・枠順確定版",
      morning: "当日朝・更新版",
    };
    const hasSettled = data.results && data.results.race_date === raceDate && (data.results.settlements || []).length > 0;
    const phaseLabel = hasSettled ? "結果・学習反映済" : (phaseMap[pred.phase] || "待機中");
    document.getElementById("meta-phase").textContent = phaseLabel;

    if (data.generated_at) {
      document.getElementById("meta-updated").textContent = `更新: ${data.generated_at.replace("T", " ").slice(0, 16)} JST`;
    }

    const banner = document.getElementById("sample-banner");
    banner.classList.toggle("hidden", !data.is_sample);
  }

  function renderKPIs(data) {
    const perf = data.performance || {};
    const hitRate = Number(perf.hit_rate || 0);
    const roi = Number(perf.roi || 0);
    const targetHit = Number(perf.target_hit_rate || 30);
    const targetRoi = Number(perf.target_roi || 120);
    const profit = Number(perf.profit || 0);
    const buy = Number(perf.buy_races || 0);
    const skip = Number(perf.skip_races || 0);
    const total = Number(perf.total_races || 0);
    const hits = Number(perf.hit_races || 0);

    document.getElementById("kpi-hit-rate").textContent = buy > 0 ? `${hitRate.toFixed(1)}%` : "—%";
    document.getElementById("kpi-hit-count").textContent = `${hits} / ${buy}戦`;
    document.getElementById("bar-hit-rate").style.width = `${Math.min(100, (hitRate / targetHit) * 100).toFixed(1)}%`;

    document.getElementById("kpi-roi").textContent = buy > 0 ? `${roi.toFixed(1)}%` : "—%";
    const roiStatus = document.getElementById("kpi-roi-status");
    if (buy === 0) {
      roiStatus.textContent = "集計待ち";
    } else if (roi >= targetRoi) {
      roiStatus.textContent = "目標達成";
      roiStatus.style.color = "var(--hit-fg)";
    } else {
      roiStatus.textContent = `あと ${(targetRoi - roi).toFixed(1)}pt`;
      roiStatus.style.color = "var(--ink-secondary)";
    }
    document.getElementById("bar-roi").style.width = `${Math.min(100, (roi / targetRoi) * 100).toFixed(1)}%`;

    const profitEl = document.getElementById("kpi-profit");
    profitEl.textContent = formatSignedYen(profit);
    profitEl.classList.toggle("kpi-positive", profit > 0);
    profitEl.classList.toggle("kpi-negative", profit < 0);

    document.getElementById("kpi-stake").textContent = formatYen(perf.total_stake || 0);
    document.getElementById("kpi-return").textContent = formatYen(perf.total_return || 0);

    document.getElementById("kpi-buy-count").textContent = String(buy);
    document.getElementById("kpi-skip-count").textContent = String(skip);
    document.getElementById("kpi-select-rate").textContent = total > 0
      ? `購入厳選率 ${((buy / total) * 100).toFixed(1)}%（対象 ${total}鞍）`
      : "購入厳選率 —%";
  }

  function renderVenueFilters(races) {
    const container = document.getElementById("venue-filters");
    const venues = Array.from(new Set(races.map((r) => r.race.venue)));
    const buttons = [{ key: "ALL", label: `全場 (${races.length})` }];
    venues.forEach((v) => {
      const cnt = races.filter((r) => r.race.venue === v).length;
      buttons.push({ key: v, label: `${v} (${cnt})` });
    });

    container.innerHTML = buttons
      .map(
        (b) => `<button type="button" class="filter-btn ${state.selectedVenue === b.key ? "active" : ""}" data-venue="${esc(b.key)}">${esc(b.label)}</button>`
      )
      .join("");

    container.querySelectorAll(".filter-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedVenue = btn.getAttribute("data-venue");
        renderRaces();
      });
    });
  }

  function renderRaces() {
    const data = state.data;
    const allRaces = (data && data.predictions && data.predictions.races) || [];
    const weights = (data && data.learning_memory && data.learning_memory.agent_weights) || {};
    const frameColors = (data && data.frame_colors) || DEFAULT_FRAME_COLORS;

    document.getElementById("tab-races-count").textContent = String(allRaces.length);
    renderVenueFilters(allRaces);

    const filtered = allRaces.filter((item) => {
      if (state.selectedVenue !== "ALL" && item.race.venue !== state.selectedVenue) return false;
      if (state.buyOnly && item.chair_decision.decision !== "BUY") return false;
      return true;
    });

    const container = document.getElementById("races-container");
    if (filtered.length === 0) {
      container.innerHTML = `<div class="empty-state">条件に一致するレースはありません。</div>`;
      return;
    }

    container.innerHTML = filtered
      .map((item) => {
        const race = item.race;
        const chair = item.chair_decision;
        const isBuy = chair.decision === "BUY";
        const frameByHorseNo = {};
        (race.horses || []).forEach((h) => {
          frameByHorseNo[h.horse_no] = h.frame_no;
        });

        const track = race.track || {};
        const trackDetails = [
          `${race.surface}${race.distance}m(${race.direction})`,
          `天候:${track.weather || "—"}`,
          `馬場:${track.condition || "—"}`,
        ];
        if (track.cushion_value != null) trackDetails.push(`クッション値:${track.cushion_value}`);
        if (track.moisture_rate) trackDetails.push(`含水率:${track.moisture_rate}`);

        const marksHtml = ["◎", "○", "▲", "△", "☆"]
          .map((sym) => {
            const m = chair.marks && chair.marks[sym];
            if (!m) return "";
            const chip = frameChip(m.horse_no, frameByHorseNo[m.horse_no] || 1, frameColors);
            return `<div class="mark-item"><span class="mark-symbol">${sym}</span>${chip}<span>${esc(m.horse_name)}</span></div>`;
          })
          .join("");

        const consensusHtml = (chair.consensus_points || []).length
          ? `<div class="point-block"><strong>専門AIの一致点</strong><ul>${chair.consensus_points.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>`
          : "";
        const conflictHtml = (chair.conflict_points || []).length
          ? `<div class="point-block"><strong>意見が割れた論点</strong><ul>${chair.conflict_points.map((x) => `<li>${esc(x)}</li>`).join("")}</ul></div>`
          : "";

        let betsHtml = `<p class="skip-note">議長AI判断：今回は優位性不足のため見送り（推奨購入額 ¥0）</p>`;
        if (isBuy && (chair.recommended_bets || []).length > 0) {
          const rows = chair.recommended_bets
            .map(
              (b) => `
              <tr>
                <td><span class="bet-type-pill">${esc(b.bet_type)}</span></td>
                <td class="tabular" style="font-weight:700;">${esc(b.combination)}</td>
                <td class="tabular" style="font-weight:700;">${formatYen(b.amount)}</td>
                <td>${esc(b.rationale)}</td>
              </tr>`
            )
            .join("");
          betsHtml = `
            <div class="bets-wrap">
              <table class="bets-table">
                <thead>
                  <tr><th>券種</th><th>買い目</th><th>推奨金額</th><th>根拠</th></tr>
                </thead>
                <tbody>${rows}</tbody>
              </table>
              <div class="stake-total-row">
                <span>合計推奨金額</span>
                <strong class="tabular">${formatYen(chair.total_stake)}</strong>
              </div>
            </div>`;
        }

        const specialistsHtml = (item.specialist_reports || [])
          .map((rep) => {
            const w = weights[rep.agent_id] ? Number(weights[rep.agent_id].weight).toFixed(2) : "1.00";
            const picks = (rep.top_picks || [])
              .slice(0, 3)
              .map(
                (p) => `<li><span>${esc(p.horse_no)}番 ${esc(p.horse_name)}</span><span class="tabular">${esc(p.score)}点</span></li>`
              )
              .join("");
            return `
              <div class="specialist-card">
                <div class="sp-head">
                  <span>${esc(rep.agent_name)}</span>
                  <span class="sp-weight">w:${w} / 自信${esc(rep.confidence)}</span>
                </div>
                <p class="sp-insight">${esc(rep.key_insight)}</p>
                <ul class="sp-picks">${picks}</ul>
              </div>`;
          })
          .join("");

        return `
          <article class="race-card ${isBuy ? "is-buy" : "is-skip"}">
            <div class="race-head">
              <div>
                <div class="race-title-line">
                  <span class="race-venue-tag">${esc(race.venue)}${esc(race.race_no)}R</span>
                  <h2 class="race-name">${esc(race.race_name)}</h2>
                  ${race.is_win5 ? `<span class="win5-tag">WIN5 第${esc(race.win5_leg || "")}戦</span>` : ""}
                </div>
                <div class="race-cond-line">${esc(trackDetails.join(" / "))}</div>
              </div>
              <div class="race-status">
                <div class="conf-box">
                  <span class="conf-label">自信度</span>
                  <span class="conf-value tabular">${esc(chair.confidence)}%</span>
                </div>
                <span class="decision-badge ${isBuy ? "badge-buy" : "badge-skip"}">${esc(chair.decision)}</span>
              </div>
            </div>

            <div class="marks-row">${marksHtml}</div>

            <div class="chair-summary">${esc(chair.summary)}</div>

            ${(consensusHtml || conflictHtml) ? `<div class="chair-points">${consensusHtml}${conflictHtml}</div>` : ""}

            ${betsHtml}

            <details class="meeting-log">
              <summary>9体の専門AI会議ログを表示</summary>
              <div class="specialists-grid">${specialistsHtml}</div>
            </details>
          </article>`;
      })
      .join("");
  }

  function buildPredictionHorseMeta(data) {
    const map = {};
    const races = (data && data.predictions && data.predictions.races) || [];
    races.forEach((item) => {
      const race = item.race || {};
      const rid = race.race_id;
      if (!rid) return;
      const entry = {};
      (race.horses || []).forEach((h) => {
        entry[String(h.horse_no)] = {
          frame_no: h.frame_no,
          win_odds: h.win_odds,
          popularity: h.popularity,
          mark: "",
        };
      });
      const marks = (item.chair_decision && item.chair_decision.marks) || {};
      ["◎", "○", "▲", "△", "☆"].forEach((sym) => {
        const m = marks[sym];
        const no = m && typeof m === "object" ? m.horse_no : m;
        if (no != null) {
          const key = String(no);
          if (!entry[key]) entry[key] = { frame_no: 1, win_odds: null, popularity: null, mark: "" };
          if (!entry[key].mark) entry[key].mark = sym;
        }
      });
      map[rid] = entry;
    });
    return map;
  }

  function renderWin5() {
    const data = state.data;
    const win5 = data && data.win5;
    const frameColors = (data && data.frame_colors) || DEFAULT_FRAME_COLORS;
    const container = document.getElementById("win5-container");
    const tabCountEl = document.getElementById("tab-win5-count");

    if (!win5 || !win5.plans || win5.plans.length === 0) {
      if (tabCountEl) tabCountEl.textContent = "4プラン";
      container.innerHTML = `<div class="empty-state">この開催日のWIN5予想データはまだありません。</div>`;
      return;
    }

    const PLAN_ORDER = { compact: 0, select16: 1, standard: 2, wide: 3 };
    const sortedPlans = [...win5.plans].sort(
      (a, b) => (PLAN_ORDER[a.plan_id] ?? 99) - (PLAN_ORDER[b.plan_id] ?? 99)
    );
    if (tabCountEl) tabCountEl.textContent = `${sortedPlans.length}プラン`;
    const gridModClass = sortedPlans.length >= 4 ? "win5-plans-grid--4" : "win5-plans-grid--3";

    const predMeta = buildPredictionHorseMeta(data);

    const targetsHtml = (win5.target_races || [])
      .map(
        (t) => `
        <div class="win5-target-card">
          <div class="win5-leg-no">WIN${esc(t.leg_no)}</div>
          <div class="win5-target-name">${esc(t.venue)}${esc(t.race_no)}R ${esc(t.race_name)}</div>
          <div class="win5-target-meta">${esc(t.course)} / 自信度 ${esc(t.confidence)}%</div>
        </div>`
      )
      .join("");

    const plansHtml = sortedPlans
      .map((plan) => {
        const legsHtml = (plan.legs || [])
          .map((leg) => {
            const legMeta = predMeta[leg.race_id] || {};
            const horsesHtml = (leg.horses || [])
              .map((h) => {
                const fb = legMeta[String(h.horse_no)] || {};
                const mark = h.mark || fb.mark || "";
                const odds = h.win_odds != null ? h.win_odds : fb.win_odds;
                const frameNo = h.frame_no || fb.frame_no || 1;
                const markHtml = mark
                  ? `<span class="win5-mark ${mark === "◎" ? "mark-honmei" : ""}">${esc(mark)}</span>`
                  : "";
                const oddsHtml = odds != null
                  ? `<span class="win5-odds tabular ${Number(odds) >= 10 ? "odds-longshot" : ""}">${Number(odds).toFixed(1)}倍</span>`
                  : "";
                return `
                  <span class="plan-horse-pill">
                    ${markHtml}
                    ${frameChip(h.horse_no, frameNo, frameColors)}
                    <span class="win5-horse-name">${esc(h.horse_name)}</span>
                    ${oddsHtml}
                  </span>`;
              })
              .join("");
            return `
              <div class="plan-leg-row">
                <div class="plan-leg-label">WIN${esc(leg.leg_no)}｜${esc(leg.venue)}${esc(leg.race_no)}R ${esc(leg.race_name)}（${esc(leg.horses.length)}頭）</div>
                <div class="plan-horses">${horsesHtml}</div>
              </div>`;
          })
          .join("");

        return `
          <article class="plan-card plan-${esc(plan.plan_id)}">
            <div class="plan-header">
              <h2 class="plan-title">${esc(plan.name)}</h2>
              <span class="plan-strategy">${esc(plan.strategy_label)}</span>
            </div>
            <div class="plan-budget-row">
              <span class="plan-cost tabular">${formatYen(plan.total_cost)}</span>
              <span class="plan-combos tabular">${esc(plan.combinations)}点 × ¥100</span>
            </div>
            <p class="plan-concept">${esc(plan.concept)}</p>
            <div class="plan-legs">${legsHtml}</div>
          </article>`;
      })
      .join("");

    container.innerHTML = `
      <div class="win5-targets">${targetsHtml}</div>
      <div class="win5-plans-grid ${gridModClass}">${plansHtml}</div>
    `;
  }

  function renderResultsAndLearning() {
    const data = state.data;
    const results = data && data.results;
    const perf = (data && data.performance) || {};
    const mem = (data && data.learning_memory) || {};
    const availableDates = new Set((data && data.dates) || []);
    const container = document.getElementById("results-container");

    // 1. Settled Races Section (with refund display)
    let settlementsHtml = `<div class="empty-state">この開催日のレース結果・振り返りデータはまだありません。</div>`;
    if (results && (results.settlements || []).length > 0) {
      const rows = results.settlements
        .map((s) => {
          const refundedStake = Number(s.refunded_stake || 0);
          const refundedTickets = s.refunded_tickets || [];
          const isAllRefunded = s.decision === "BUY" && Number(s.total_stake || 0) === 0 && refundedStake > 0;

          let pill = `<span class="status-pill pill-skip">SKIP</span>`;
          if (isAllRefunded) {
            pill = `<span class="status-pill pill-refund">全額返還</span>`;
          } else if (s.decision === "BUY") {
            pill = s.is_hit
              ? `<span class="status-pill pill-hit">的中</span>`
              : `<span class="status-pill pill-miss">不的中</span>`;
          }

          let refundBadge = "";
          if (refundedStake > 0) {
            const ticketText = refundedTickets
              .map((t) => `${t.bet_type} ${t.combination}`)
              .join(", ");
            const detail = ticketText ? `（${esc(ticketText)}）` : "";
            refundBadge = `<div class="refund-detail"><span class="status-pill pill-refund">返還 ${formatYen(refundedStake)}</span>${detail ? `<span class="refund-tickets">${detail}</span>` : ""}</div>`;
          }

          const top3 = (s.finishing_top3 || [])
            .map((r) => `${esc(r.rank)}着:${esc(r.horse_no)}番`)
            .join(" / ");
          const profitCls = s.profit > 0 ? "kpi-positive" : s.profit < 0 ? "kpi-negative" : "";
          return `
            <tr>
              <td><strong>${esc(s.venue)}${esc(s.race_no)}R</strong> ${esc(s.race_name)}</td>
              <td>${pill}${isAllRefunded ? "" : (refundedStake > 0 ? `<div class="refund-sub-pill">一部返還</div>` : "")}</td>
              <td class="tabular" style="white-space:nowrap;">${top3 || "—"}</td>
              <td class="tabular" style="white-space:nowrap;">${formatYen(s.total_stake)}${refundBadge}</td>
              <td class="tabular" style="white-space:nowrap;">${formatYen(s.total_return)}</td>
              <td class="tabular ${profitCls}" style="white-space:nowrap;font-weight:700;">${formatSignedYen(s.profit)}</td>
              <td style="min-width:220px;">${esc(s.reflection_summary || "—")}</td>
            </tr>`;
        })
        .join("");

      settlementsHtml = `
        <div class="section-block">
          <h2 class="section-heading">
            <span>レース結果・振り返り（${formatDateJP(results.race_date)}）</span>
          </h2>
          <div class="result-table-wrap">
            <table class="result-table">
              <thead>
                <tr><th>レース</th><th>判定</th><th>確定上位</th><th>投資</th><th>回収</th><th>収支</th><th>振り返りAI</th></tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>`;
    }

    // 2. WIN5 Settlement Section (selected date)
    let win5ResHtml = "";
    if (results && results.win5_settlement && (results.win5_settlement.plans || []).length > 0) {
      const w5 = results.win5_settlement;
      const planRows = w5.plans
        .map((p) => {
          const pill = p.is_hit
            ? `<span class="status-pill pill-hit">的中</span>`
            : `<span class="status-pill pill-miss">不的中 (${esc(p.matched_legs)}/5)</span>`;
          return `
            <tr>
              <td><strong>${esc(p.name)}</strong></td>
              <td>${pill}</td>
              <td class="tabular">${formatYen(p.cost)}</td>
              <td class="tabular">${formatYen(p.return)}</td>
              <td class="tabular ${p.profit > 0 ? "kpi-positive" : p.profit < 0 ? "kpi-negative" : ""}" style="font-weight:700;">${formatSignedYen(p.profit)}</td>
            </tr>`;
        })
        .join("");
      win5ResHtml = `
        <div class="section-block">
          <h2 class="section-heading">
            <span>WIN5 結果サマリー（${formatDateJP(results.race_date)}）</span>
            <span class="meta-chip tabular">払戻 ${formatYen(w5.payout || 0)}</span>
          </h2>
          <div class="result-table-wrap">
            <table class="result-table">
              <thead><tr><th>プラン</th><th>判定</th><th>投資</th><th>回収</th><th>収支</th></tr></thead>
              <tbody>${planRows}</tbody>
            </table>
          </div>
        </div>`;
    }

    // 3. WIN5 Cumulative KPI Cards
    const w5s = perf.win5_stats || {};
    const w5Days = Number(w5s.total_days || 0);
    const w5Stake = Number(w5s.total_stake || 0);
    const w5Ret = Number(w5s.total_return || 0);
    const w5Profit = w5Ret - w5Stake;
    const w5Roi = Number(w5s.roi || 0);
    const w5ProfitCls = w5Profit > 0 ? "kpi-positive" : w5Profit < 0 ? "kpi-negative" : "";
    const win5KpiHtml = `
      <div class="section-block">
        <h2 class="section-heading">
          <span>WIN5 累積成績</span>
          <span class="meta-chip tabular">集計 ${w5Days}開催日</span>
        </h2>
        <div class="win5-kpi-grid">
          <div class="win5-kpi-tile">
            <div class="win5-kpi-label">WIN5 累計回収率</div>
            <div class="win5-kpi-value tabular">${w5Stake > 0 ? `${w5Roi.toFixed(1)}%` : "—%"}</div>
            <div class="win5-kpi-sub tabular">投資 ${formatYen(w5Stake)} / 回収 ${formatYen(w5Ret)}</div>
          </div>
          <div class="win5-kpi-tile">
            <div class="win5-kpi-label">WIN5 累計収支</div>
            <div class="win5-kpi-value tabular ${w5ProfitCls}">${formatSignedYen(w5Profit)}</div>
            <div class="win5-kpi-sub">全プラン合計ベース</div>
          </div>
          <div class="win5-kpi-tile">
            <div class="win5-kpi-label">プラン別 的中数</div>
            <div class="win5-kpi-hits tabular">
              <span>少点数 <strong>${esc(w5s.compact_hits || 0)}</strong></span>
              <span>厳選16点 <strong>${esc(w5s.select16_hits || 0)}</strong></span>
              <span>標準 <strong>${esc(w5s.standard_hits || 0)}</strong></span>
              <span>広め <strong>${esc(w5s.wide_hits || 0)}</strong></span>
            </div>
            <div class="win5-kpi-sub">対象 ${w5Days}開催日</div>
          </div>
        </div>
      </div>`;

    // 4. Daily Performance History Table
    const dailyHistory = Array.isArray(perf.daily_history) ? [...perf.daily_history].reverse() : [];
    let dailyHistoryHtml = "";
    if (dailyHistory.length > 0) {
      const dRows = dailyHistory
        .map((d) => {
          const buy = Number(d.buy_races || 0);
          const skip = Number(d.skip_races || 0);
          const hits = Number(d.hit_races || 0);
          const stake = Number(d.stake || 0);
          const ret = Number(d.return || 0);
          const profit = Number(d.profit || 0);
          const hr = buy > 0 ? `${((hits / buy) * 100).toFixed(1)}%` : "—";
          const roi = stake > 0 ? `${((ret / stake) * 100).toFixed(1)}%` : "—";
          const pCls = profit > 0 ? "kpi-positive" : profit < 0 ? "kpi-negative" : "";
          const w5Info = d.win5 && Array.isArray(d.win5.plans)
            ? (d.win5.plans.some((p) => p.is_hit)
                ? `<span class="status-pill pill-hit">的中</span>`
                : `<span class="status-pill pill-miss">不的中</span>`)
            : "—";
          const dateLabel = formatDateJP(d.race_date);
          const dateCell = availableDates.has(d.race_date)
            ? `<button type="button" class="date-link-btn tabular" data-jump-date="${esc(d.race_date)}">${esc(dateLabel)}</button>`
            : `<span class="tabular">${esc(dateLabel)}</span>`;
          return `
            <tr>
              <td style="white-space:nowrap;">${dateCell}</td>
              <td class="tabular">${esc(d.total_races || 0)}</td>
              <td class="tabular" style="white-space:nowrap;">${buy} / ${skip}</td>
              <td class="tabular">${hits}</td>
              <td class="tabular">${hr}</td>
              <td class="tabular" style="white-space:nowrap;">${formatYen(stake)}</td>
              <td class="tabular" style="white-space:nowrap;">${formatYen(ret)}</td>
              <td class="tabular ${pCls}" style="white-space:nowrap;font-weight:700;">${formatSignedYen(profit)}</td>
              <td class="tabular" style="font-weight:700;">${roi}</td>
              <td>${w5Info}</td>
            </tr>`;
        })
        .join("");

      dailyHistoryHtml = `
        <div class="section-block">
          <h2 class="section-heading">
            <span>日別収支推移</span>
            <span class="meta-chip tabular">累計 ${dailyHistory.length}開催日</span>
          </h2>
          <div class="result-table-wrap">
            <table class="result-table">
              <thead>
                <tr><th>開催日</th><th>対象</th><th>BUY/SKIP</th><th>的中</th><th>的中率</th><th>投資</th><th>回収</th><th>収支</th><th>回収率</th><th>WIN5</th></tr>
              </thead>
              <tbody>${dRows}</tbody>
            </table>
          </div>
        </div>`;
    }

    // 5. Learning Memory Section (including consolidated lessons & venue patterns)
    const weightEntries = Object.values(mem.agent_weights || {}).sort((a, b) => Number(b.weight) - Number(a.weight));
    const weightsHtml = weightEntries
      .map((w) => {
        const val = Number(w.weight || 1.0);
        const pct = Math.max(8, Math.min(100, ((val - 0.5) / 1.3) * 100));
        const ev = Number(w.evaluated || 0);
        const t3 = Number(w.top3_hits || 0);
        const rate = ev > 0 ? `${Math.round((t3 / ev) * 100)}%` : "—";
        const roiTxt = ev > 0 && w.roi != null ? ` / 回収${Math.round(Number(w.roi))}%` : "";
        return `
          <div class="weight-row">
            <span>${esc(w.name)}</span>
            <div class="weight-bar-track"><div class="weight-bar-fill" style="width:${pct.toFixed(1)}%"></div></div>
            <span class="tabular" style="font-weight:700;text-align:right;">${val.toFixed(2)}</span>
            <span class="tabular" style="color:var(--ink-muted);text-align:right;">複${rate}${roiTxt}</span>
          </div>`;
      })
      .join("");

    const consolidated = Array.isArray(mem.consolidated_lessons) ? mem.consolidated_lessons : [];
    const lastCons = Number(mem.last_consolidated_at_reflections || 0);
    const totalRefs = Number(mem.total_reflections || 0);
    const consolidatedHtml = `
      <div class="consolidated-box">
        <div class="consolidated-head">
          <strong>統合ルール（長期原則・10回ごとに要約）</strong>
          <span class="consolidated-meta tabular">${
            consolidated.length > 0
              ? `最終統合: ${lastCons}件時点`
              : `次回統合まであと ${Math.max(0, 10 - (totalRefs - lastCons))}件`
          }</span>
        </div>
        ${
          consolidated.length > 0
            ? `<ul class="consolidated-list">${consolidated.map((p) => `<li>${esc(p)}</li>`).join("")}</ul>`
            : `<p class="consolidated-empty">振り返り10件ごとにノイズを除外した普遍原則へ自動統合されます。</p>`
        }
      </div>`;

    const lessons = mem.recent_lessons || [];
    const lessonsHtml = lessons.length
      ? `<ul class="lesson-list">${lessons
          .slice(0, 8)
          .map(
            (l) => `
            <li class="lesson-item">
              <div class="lesson-meta">${formatDateJP(l.race_date)}｜${esc(l.race)}｜${l.is_hit ? "的中教訓" : "改善教訓"}</div>
              <div>${esc(l.lesson)}</div>
            </li>`
          )
          .join("")}</ul>`
      : `<p class="skip-note">まだ蓄積された教訓はありません。</p>`;

    const venuePatterns = Array.isArray(mem.venue_patterns) ? mem.venue_patterns : [];
    const venuePatternsHtml = venuePatterns.length
      ? `<div class="venue-patterns-block">
           <h3 class="sub-heading">競馬場・馬場バイアス知見</h3>
           <ul class="venue-pattern-list">${venuePatterns.slice(0, 6).map((p) => `<li>${esc(p)}</li>`).join("")}</ul>
         </div>`
      : "";

    const betStats = Object.entries(mem.bet_type_stats || {});
    const betStatsHtml = betStats.length
      ? `<div class="result-table-wrap" style="margin-top:14px;">
           <table class="result-table">
             <thead><tr><th>券種</th><th>的中/点数</th><th>投資</th><th>回収</th><th>回収率</th></tr></thead>
             <tbody>${betStats
               .map(
                 ([bt, st]) => `
                 <tr>
                   <td><span class="bet-type-pill">${esc(bt)}</span></td>
                   <td class="tabular">${esc(st.hits)} / ${esc(st.count)}</td>
                   <td class="tabular">${formatYen(st.stake)}</td>
                   <td class="tabular">${formatYen(st.return)}</td>
                   <td class="tabular" style="font-weight:700;">${Number(st.roi || 0).toFixed(1)}%</td>
                 </tr>`
               )
               .join("")}
             </tbody>
           </table>
         </div>`
      : "";

    const learningHtml = `
      <div class="section-block">
        <h2 class="section-heading">
          <span>学習メモリ（自己進化ステータス）</span>
          <span class="meta-chip">累計振り返り ${esc(totalRefs)}件</span>
        </h2>
        ${consolidatedHtml}
        <div class="memory-grid">
          <div>
            <h3 class="sub-heading">専門AI 相対信頼度重み（平均1.00 / 0.50〜1.80）</h3>
            ${weightsHtml}
            ${betStatsHtml}
          </div>
          <div>
            <h3 class="sub-heading">最新蓄積教訓（次回10AI会議へ自動注入）</h3>
            ${lessonsHtml}
            ${venuePatternsHtml}
          </div>
        </div>
      </div>`;

    container.innerHTML = `${settlementsHtml}${win5ResHtml}${win5KpiHtml}${dailyHistoryHtml}${learningHtml}`;

    // Wire clickable date links in daily history table
    container.querySelectorAll("[data-jump-date]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ymd = btn.getAttribute("data-jump-date");
        if (ymd) switchRaceDate(ymd);
      });
    });
  }

  async function init() {
    setupTabs();
    const buyToggle = document.getElementById("buy-only-toggle");
    buyToggle.addEventListener("change", () => {
      state.buyOnly = buyToggle.checked;
      renderRaces();
    });

    const dateSelector = document.getElementById("date-selector");
    if (dateSelector) {
      dateSelector.addEventListener("change", () => {
        switchRaceDate(dateSelector.value);
      });
    }

    try {
      const resp = await fetch(`./data/dashboard.json?t=${Date.now()}`, { cache: "no-store" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      state.latestData = data;
      state.data = data;
      state.activeDate = getLatestDate(data);

      renderHeader(data);
      renderKPIs(data);
      renderRaces();
      renderWin5();
      renderResultsAndLearning();
    } catch (err) {
      document.getElementById("meta-phase").textContent = "読込エラー";
      document.getElementById("races-container").innerHTML =
        `<div class="empty-state">ダッシュボードデータの読み込みに失敗しました（<code>./data/dashboard.json</code>）。<br>初回セットアップ時は <code>python -m src.main demo</code> または GitHub Actions を実行してください。</div>`;
      console.error("Failed to load dashboard data:", err);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
