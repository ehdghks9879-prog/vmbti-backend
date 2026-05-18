/**
 * frames.js — 5프레임 결과 렌더링 + 깊은 분석 페이지
 * ─────────────────────────────────────────────────────────
 * 책임:
 *  - VocalMBTIResult JSON을 받아 5프레임 UI에 매핑
 *  - 4축 게이지 / 고유성 미터 / 셀럽 리스트 / 깊은 분석 매트릭스 그리기
 */

(function (global) {
  "use strict";

  // 마마무 4인 컬러 매핑 (Frame 4 셀럽 행 색상)
  const CELEB_COLORS = {
    "솔라":   { bg: "#f4d35e", glow: "rgba(244, 211, 94, 0.4)" },
    "휘인":   { bg: "#2a9d8f", glow: "rgba(42, 157, 143, 0.4)" },
    "화사":   { bg: "#9b5de5", glow: "rgba(155, 93, 229, 0.4)" },
    "문별":   { bg: "#f4a261", glow: "rgba(244, 162, 97, 0.4)" },
    "태연":   { bg: "#5b8def", glow: "rgba(91, 141, 239, 0.4)" },
    "아이유": { bg: "#ec9bd1", glow: "rgba(236, 155, 209, 0.4)" },
    "백예린": { bg: "#7f5af0", glow: "rgba(127, 90, 240, 0.4)" },
    "권진아": { bg: "#06d6a0", glow: "rgba(6, 214, 160, 0.4)" },
    "비비":   { bg: "#ef476f", glow: "rgba(239, 71, 111, 0.4)" },
  };

  // 아바타 이미지 매핑 — 마마무 4인 (추후 진짜 사진으로 교체 가능)
  // 파일 위치: static/img/celebs/{name}.svg 또는 .png/.jpg
  // 진짜 RBW 공식 사진 받으시면 이 매핑의 값만 갱신 (예: "sola.jpg")
  const CELEB_AVATAR_FILES = {
    "솔라":   "sola.svg",
    "휘인":   "wheein.svg",
    "화사":   "hwasa.svg",
    "문별":   "moonbyul.svg",
    // 확장 5인 — 추후 SVG/사진 추가 시 여기에 매핑
    // "태연":   "taeyeon.svg",
    // "아이유": "iu.svg",
    // ...
  };

  function pickAxisLetter(value, highChar, lowChar) {
    return value >= 0.5 ? highChar : lowChar;
  }

  function renderResult(result) {
    // ── Aggregate 결과 vs 단일 결과 호환 ──
    // aggregate 응답 구조: { aggregate: {...}, per_clip: [...], reliability_tier, ... }
    // 단일 응답 구조: 모든 필드가 root에 있음
    const isAggregate = !!(result.aggregate && result.per_clip);
    const view = isAggregate ? result.aggregate : result;

    // ── Frame 1 ─────────────────────────────────────
    document.getElementById("frame1Text").textContent = view.frames["1_attention"] || "분석 완료";
    document.getElementById("frame1Sub").textContent =
      view.uniqueness && view.uniqueness.tier_desc
        ? view.uniqueness.tier_desc
        : "100차원으로 보컬 신호를 검토했습니다.";

    // Reliability 카드 (aggregate 모드에서만)
    const relCard = document.getElementById("reliabilityCard");
    if (isAggregate && relCard) {
      relCard.hidden = false;
      const tier = result.reliability_tier || "medium";
      const tierLabels = {
        "very_high": "★★★ 매우 높음",
        "high": "★★ 높음",
        "medium": "★ 보통",
        "low": "단일 클립 — 정확도 제한",
      };
      const tierEl = document.getElementById("reliabilityTier");
      tierEl.textContent = tierLabels[tier] || tier;
      tierEl.setAttribute("data-tier", tier);
      document.getElementById("reliabilityDesc").textContent = result.reliability_desc || "";
      document.getElementById("reliabilityN").textContent = result.n_clips;
      document.getElementById("reliabilityConsensus").textContent = Math.round((result.code_consensus || 0) * 100);
    } else if (relCard) {
      relCard.hidden = true;
    }

    // ── Frame 2 — MBTI 코드 + 4축 게이지 ────────────
    const letters = document.querySelectorAll("#codeLetters span");
    const axes = view.axis_scores;
    const codeChars = [
      pickAxisLetter(axes.brightness, "B", "D"),
      axes.weight <= 0.5 ? "W" : "R",
      pickAxisLetter(axes.direction, "O", "I"),
      pickAxisLetter(axes.style, "P", "S"),
    ];
    letters.forEach((el, i) => { el.textContent = codeChars[i]; });

    document.getElementById("codePercentile").textContent =
      `${view.code}-${String(Math.round(view.type_percentile)).padStart(2, "0")} · 타입 내 상위 ${(100 - view.type_percentile).toFixed(1)}%`;

    document.getElementById("frame2Sub").textContent =
      view.code_description || (view.frames && view.frames["2_code_intro"]);

    // 4축 게이지 fill + mark
    const axisOrder = ["brightness", "weight", "direction", "style"];
    document.querySelectorAll(".axis-gauge").forEach((g) => {
      const ax = g.dataset.axis;
      const v = axes[ax] || 0.5;
      const pct = Math.round(v * 100);
      g.querySelector(".axis-fill").style.setProperty("--v", pct + "%");
      g.querySelector(".axis-mark").style.setProperty("--p", pct + "%");
    });

    // ── Frame 3 — 고유성 미터 ───────────────────────
    const u = view.uniqueness || { score: 50, tier: "—" };
    const arc = document.getElementById("meterArc");
    const len = 251;
    const fill = Math.max(0, Math.min(100, u.score));
    setTimeout(() => {
      arc.style.transition = "stroke-dashoffset 1.2s cubic-bezier(0.16, 1, 0.3, 1)";
      arc.style.strokeDashoffset = (len * (1 - fill / 100)).toString();
    }, 50);

    animateNumber(document.getElementById("meterNumber"), 0, fill, 1200);
    document.getElementById("meterTier").textContent = u.tier || "—";
    document.getElementById("frame3Sub").textContent =
      ((view.frames && view.frames["3_rarity"]) || "") + (u.tier_desc ? "\n\n" + u.tier_desc : "");

    const tagBox = document.getElementById("outlierTags");
    tagBox.innerHTML = "";
    (view.outliers?.high || []).forEach((label) => {
      const t = document.createElement("span");
      t.className = "outlier-tag high";
      t.textContent = "↑ " + label;
      tagBox.appendChild(t);
    });
    (view.outliers?.low || []).forEach((label) => {
      const t = document.createElement("span");
      t.className = "outlier-tag low";
      t.textContent = "↓ " + label;
      tagBox.appendChild(t);
    });
    if (tagBox.children.length === 0) {
      const t = document.createElement("span");
      t.className = "outlier-tag";
      t.style.background = "rgba(255,255,255,0.04)";
      t.style.color = "var(--text-tertiary)";
      t.style.border = "1px solid var(--border-subtle)";
      t.textContent = "축 극단치 없음 — 균형형";
      tagBox.appendChild(t);
    }

    // ── Frame 4 — 셀럽 매칭 ─────────────────────────
    document.getElementById("frame4Sub").textContent = (view.frames && view.frames["4_celeb"]) || "";
    const celebList = document.getElementById("celebList");
    celebList.innerHTML = "";
    const top = (view.celeb_matches || []).slice(0, 5);
    top.forEach((m, i) => {
      const color = CELEB_COLORS[m.name] || { bg: "#5e6577", glow: "rgba(94, 101, 119, 0.3)" };
      const avatarFile = CELEB_AVATAR_FILES[m.name];
      const initial = m.name.slice(0, 1);
      const row = document.createElement("div");
      row.className = "celeb-row";
      row.style.setProperty("--celeb-color", color.bg);
      row.style.setProperty("--celeb-glow", color.glow);

      // 아바타: 이미지 있으면 <img>, 없으면 이니셜 글자
      // <img>는 onerror 시 이니셜로 자동 폴백
      const avatarHtml = avatarFile
        ? `<div class="celeb-avatar has-img">
             <img src="/static/img/celebs/${avatarFile}" alt="${escapeHtml(m.name)}"
                  onerror="this.style.display='none';this.nextElementSibling.style.display='grid';">
             <span class="celeb-avatar-fallback">${escapeHtml(initial)}</span>
           </div>`
        : `<div class="celeb-avatar"><span class="celeb-avatar-fallback">${escapeHtml(initial)}</span></div>`;

      row.innerHTML = `
        ${avatarHtml}
        <div class="celeb-info">
          <div class="celeb-name">${escapeHtml(m.name)}</div>
          <div class="celeb-code">${escapeHtml(m.code)}</div>
        </div>
        <div class="celeb-meter">
          <div class="celeb-bar"><div class="celeb-bar-fill" data-pct="${m.similarity_percent}"></div></div>
          <div class="celeb-pct">${m.similarity_percent.toFixed(1)}%</div>
        </div>
      `;
      celebList.appendChild(row);
      requestAnimationFrame(() => {
        const fill = row.querySelector(".celeb-bar-fill");
        fill.style.width = m.similarity_percent + "%";
      });
    });

    // ── Frame 5 — 감정 트리거 ───────────────────────
    document.getElementById("frame5Text").textContent = (view.frames && view.frames["5_emotional"]) || "";

    // ── 깊은 분석 페이지 ────────────────────────────
    renderDeepAxes(axes);
    renderDeepMatrix(view.uniqueness?.all_reference_distances || {});
    renderDeepMeasurements(view.measurements_summary || result.measurements_summary || {});

    // ── Per-clip breakdown (aggregate 모드에서만) ──
    const perClipSec = document.getElementById("perClipSection");
    if (isAggregate && result.per_clip && result.per_clip.length > 1) {
      perClipSec.hidden = false;
      renderPerClipList(result.per_clip);
    } else if (perClipSec) {
      perClipSec.hidden = true;
    }
  }

  function renderPerClipList(perClip) {
    const target = document.getElementById("perClipList");
    if (!target) return;
    target.innerHTML = "";
    perClip.forEach((c, i) => {
      const row = document.createElement("div");
      row.className = "per-clip-row";
      row.innerHTML = `
        <div class="per-clip-index">${i + 1}</div>
        <div class="per-clip-axes">
          B=${c.axis_scores.brightness.toFixed(2)} ·
          W=${c.axis_scores.weight.toFixed(2)} ·
          D=${c.axis_scores.direction.toFixed(2)} ·
          S=${c.axis_scores.style.toFixed(2)}
        </div>
        <div class="per-clip-code">${escapeHtml(c.code)}</div>
      `;
      target.appendChild(row);
    });
  }

  function renderDeepAxes(axes) {
    const target = document.getElementById("deepAxes");
    if (!target) return;
    const defs = [
      { key: "brightness", name: "축 1 · Brightness (Bright ↔ Dark)" },
      { key: "weight",     name: "축 2 · Weight (Warm ↔ Dry)" },
      { key: "direction",  name: "축 3 · Direction (Outward ↔ Inward)" },
      { key: "style",      name: "축 4 · Style (Peak ↔ Subtle)" },
    ];
    target.innerHTML = "";
    defs.forEach((d) => {
      const v = axes[d.key];
      const wrap = document.createElement("div");
      wrap.className = "deep-axis";
      wrap.innerHTML = `
        <div class="deep-axis-name">${d.name}</div>
        <div class="deep-axis-value">${v.toFixed(3)}</div>
        <div class="deep-axis-bar"><div class="deep-axis-fill" style="width: ${(v * 100).toFixed(1)}%"></div></div>
      `;
      target.appendChild(wrap);
    });
  }

  function renderDeepMatrix(distances) {
    const target = document.getElementById("deepMatrix");
    if (!target) return;
    target.innerHTML = "";
    const entries = Object.entries(distances).sort((a, b) => a[1] - b[1]);
    entries.forEach(([name, dist]) => {
      // 거리는 0(완전 일치) ~ 1(완전 반대)
      const proximityPct = Math.max(0, (1 - dist) * 100);
      const row = document.createElement("div");
      row.className = "deep-matrix-row";
      row.innerHTML = `
        <div class="deep-matrix-name">${escapeHtml(name)}</div>
        <div class="deep-matrix-bar"><div class="deep-matrix-fill" style="width: ${proximityPct.toFixed(1)}%"></div></div>
        <div class="deep-matrix-dist">${dist.toFixed(3)}</div>
      `;
      target.appendChild(row);
    });
  }

  function renderDeepMeasurements(measurements) {
    const target = document.getElementById("deepMeasurements");
    if (!target) return;
    target.innerHTML = "";
    Object.entries(measurements).forEach(([k, v]) => {
      const row = document.createElement("div");
      row.className = "deep-measurement";
      row.innerHTML = `
        <span class="deep-measurement-key">${escapeHtml(k)}</span>
        <span class="deep-measurement-val">${typeof v === "number" ? v.toFixed(3) : v}</span>
      `;
      target.appendChild(row);
    });
  }

  function animateNumber(el, from, to, durationMs) {
    const start = performance.now();
    const step = (now) => {
      const t = Math.min(1, (now - start) / durationMs);
      const eased = 1 - Math.pow(1 - t, 3);
      const val = from + (to - from) * eased;
      el.textContent = val.toFixed(0);
      if (t < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function escapeHtml(s) {
    return String(s).replace(/[&<>"']/g, (c) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[c]));
  }

  global.VMBTI_Frames = { renderResult };
})(window);
