/**
 * app.js — VOCAL MBTI Mobile 메인 컨트롤러
 * ─────────────────────────────────────────────────────────────
 * 상태 머신:
 *   home → analyzing → result → (deep | restart)
 *
 * 입력 모드: record · upload · url
 * 결과: 5프레임 + 깊은 분석 + 공유 + JSON 다운로드
 */

(function () {
  "use strict";

  // ───────── 플랫폼 감지 (Android / iOS / 인앱브라우저) ─────────
  const UA = navigator.userAgent || "";
  const isAndroid = /Android/i.test(UA);
  const isIOS = /iPad|iPhone|iPod/.test(UA) || (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  const isCoarsePtr = window.matchMedia && window.matchMedia("(pointer: coarse)").matches;

  // 인앱브라우저(WebView) 감지 — KAKAOTALK, NAVER, Instagram, Line, Facebook, Crosswalk(구식 WebView 엔진)
  const inappRegex = /KAKAOTALK|NAVER|Instagram|Line|FBAN|FBAV|Whale|Crosswalk|; wv\)/i;
  const isInapp = inappRegex.test(UA);
  let inappName = "";
  if (/KAKAOTALK/i.test(UA)) inappName = "카카오톡";
  else if (/NAVER/i.test(UA)) inappName = "네이버 앱";
  else if (/Instagram/i.test(UA)) inappName = "인스타그램";
  else if (/Line/i.test(UA)) inappName = "라인";
  else if (/FBAN|FBAV/i.test(UA)) inappName = "페이스북";
  else if (/Crosswalk|Whale/i.test(UA) || /; wv\)/i.test(UA)) inappName = "인앱브라우저";

  const htmlEl = document.documentElement;
  if (isAndroid) htmlEl.setAttribute("data-android", "true");
  if (isIOS)     htmlEl.setAttribute("data-ios", "true");
  if (isCoarsePtr) htmlEl.setAttribute("data-touch", "true");
  if (isInapp)   htmlEl.setAttribute("data-inapp", "true");

  // 디바이스 메모리(GB) 기반 저사양 분기 — Android Chrome에서만 지원
  const lowMem = (navigator.deviceMemory || 4) <= 3;
  if (isAndroid && lowMem) htmlEl.setAttribute("data-low-perf", "true");

  // ───────── 인앱브라우저 안내 배너 ─────────
  // 자동으로 Chrome 열기는 OS 정책상 어려움 → URL 복사 + 안내만 제공
  if (isInapp) {
    const banner = document.createElement("div");
    banner.className = "inapp-banner-fixed";
    banner.innerHTML = `
      <div class="inapp-content">
        <span class="inapp-msg">⚠️ ${inappName}에서는 스크롤·녹음이 제한될 수 있습니다</span>
        <button class="inapp-copy" id="inappCopyBtn">URL 복사 → Chrome에서 열기</button>
        <button class="inapp-close" id="inappCloseBtn" aria-label="닫기">×</button>
      </div>
    `;
    document.body.insertBefore(banner, document.body.firstChild);
    document.getElementById("inappCopyBtn").addEventListener("click", async () => {
      const url = location.href;
      try {
        await navigator.clipboard.writeText(url);
        const t = document.getElementById("toast");
        if (t) {
          t.textContent = "URL 복사됨 — Chrome 앱 열고 주소창에 붙여넣기";
          t.className = "toast success";
          t.hidden = false;
          setTimeout(() => { t.hidden = true; }, 4000);
        } else {
          alert("URL이 복사되었습니다. Chrome 앱에 붙여넣어 주세요:\n" + url);
        }
      } catch (e) {
        // clipboard API 차단 시 fallback
        prompt("이 URL을 복사해서 Chrome에 붙여넣어 주세요:", url);
      }
    });
    document.getElementById("inappCloseBtn").addEventListener("click", () => {
      banner.remove();
    });
  }

  // ───────── 전역 상태 ─────────
  const state = {
    mode: "record",      // record | upload | url
    files: [],           // File[] (upload 모드, 다중)
    blob: null,          // Blob (record 모드, 단일)
    urls: [],            // string[] (url 모드, 다중)
    result: null,        // 마지막 분석 결과 JSON
    isAggregate: false,  // 응답이 aggregate 결과인지 여부
    backendMode: "unknown",
  };

  // ───────── 화면 전환 ─────────
  const screens = {
    home:      document.getElementById("screenHome"),
    analyzing: document.getElementById("screenAnalyzing"),
    result:    document.getElementById("screenResult"),
    deep:      document.getElementById("screenDeep"),
  };

  function showScreen(name) {
    Object.entries(screens).forEach(([k, el]) => {
      el.setAttribute("data-active", k === name ? "true" : "false");
    });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  // ───────── 토스트 ─────────
  let toastTimer = null;
  function toast(message, kind = "") {
    const el = document.getElementById("toast");
    el.textContent = message;
    el.className = "toast" + (kind ? " " + kind : "");
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
  }

  // ───────── 입력 모드 탭 ─────────
  document.querySelectorAll(".input-tab").forEach((tab) => {
    tab.addEventListener("click", () => {
      const mode = tab.dataset.mode;
      state.mode = mode;
      document.querySelectorAll(".input-tab").forEach((t) => {
        const active = t.dataset.mode === mode;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", active ? "true" : "false");
      });
      document.querySelectorAll(".input-panel").forEach((p) => {
        p.classList.toggle("active", p.dataset.panel === mode);
      });
      updateCTA();
      haptic(8);
    });
  });

  // ───────── RECORDER 초기화 ─────────
  const recorder = new VocalRecorder({
    canvas:  document.getElementById("recorderCanvas"),
    timerEl: document.getElementById("recorderTimer"),
    btnEl:   document.getElementById("btnRecord"),
    hintEl:  document.getElementById("recordHint"),
    onState: (evt) => {
      if (evt.type === "stopped") {
        state.blob = evt.blob;
        updateCTA();
      } else if (evt.type === "error") {
        toast("마이크 권한이 필요합니다 (설정 확인)", "error");
      }
    },
  });
  document.getElementById("btnRecord").addEventListener("click", () => recorder.toggle());

  // ───────── 파일 업로드 (다중 지원) ─────────
  const fileInput = document.getElementById("fileInput");
  const fileList = document.getElementById("fileList");

  function renderFileList() {
    fileList.innerHTML = "";
    if (state.files.length === 0) {
      fileList.hidden = true;
      return;
    }
    fileList.hidden = false;
    state.files.forEach((f, idx) => {
      const li = document.createElement("li");
      li.className = "file-list-item";
      li.innerHTML = `
        <div class="file-list-index">${idx + 1}</div>
        <div class="file-list-info">
          <div class="file-list-name"></div>
          <div class="file-list-size">${formatBytes(f.size)}</div>
        </div>
        <button class="file-list-remove" aria-label="제거" data-idx="${idx}">×</button>
      `;
      li.querySelector(".file-list-name").textContent = f.name;
      li.querySelector(".file-list-remove").addEventListener("click", () => {
        state.files.splice(idx, 1);
        renderFileList();
        updateCTA();
        haptic(8);
      });
      fileList.appendChild(li);
    });
  }

  fileInput.addEventListener("change", (e) => {
    const newFiles = Array.from(e.target.files || []);
    if (newFiles.length === 0) return;
    // 합쳐서 검증
    const combined = [...state.files, ...newFiles];
    if (combined.length > 10) {
      toast("최대 10개 클립까지 가능합니다", "error");
      fileInput.value = "";
      return;
    }
    for (const f of newFiles) {
      if (f.size > 50 * 1024 * 1024) {
        toast(`'${f.name}' 이 50MB를 초과합니다`, "error");
        fileInput.value = "";
        return;
      }
    }
    state.files = combined;
    renderFileList();
    fileInput.value = "";
    updateCTA();
    haptic(10);
  });

  // ───────── URL 입력 (다중 — 줄바꿈/쉼표 구분) ─────────
  const urlInput = document.getElementById("urlInput");
  urlInput.addEventListener("input", () => {
    state.urls = urlInput.value
      .split(/[\n,;]/)
      .map((s) => s.trim())
      .filter((s) => /^https?:\/\/.+/.test(s));
    updateCTA();
  });

  // ───────── CTA 활성화 로직 ─────────
  function updateCTA() {
    const btn = document.getElementById("btnAnalyze");
    let ready = false;
    if (state.mode === "record") ready = !!state.blob;
    else if (state.mode === "upload") ready = state.files.length > 0;
    else if (state.mode === "url") ready = state.urls.length > 0;
    btn.disabled = !ready;
    // CTA 라벨 — 다중 입력 시 클립 수 표시
    const lbl = btn.querySelector(".cta-text");
    if (lbl) {
      if (state.mode === "upload" && state.files.length > 1) {
        lbl.textContent = `${state.files.length}개 클립 분석 시작`;
      } else if (state.mode === "url" && state.urls.length > 1) {
        lbl.textContent = `${state.urls.length}개 URL 분석 시작`;
      } else {
        lbl.textContent = "분석 시작";
      }
    }
  }
  updateCTA();

  // ───────── 분석 시작 ─────────
  document.getElementById("btnAnalyze").addEventListener("click", async () => {
    haptic(15);
    showScreen("analyzing");
    startAnalyzingAnimation();

    try {
      let result;
      // Aggregate vs single 분기
      if (state.mode === "upload" && state.files.length > 0) {
        // 1개여도 aggregate API 호출 (per-clip = 1, reliability="low")
        result = await analyzeAggregate(state.files);
        state.isAggregate = true;
      } else if (state.mode === "url") {
        if (state.urls.length === 1) {
          result = await analyzeUrl(state.urls[0]);
          state.isAggregate = false;
        } else {
          // 다중 URL은 현재 백엔드 미지원 — 첫 URL만 (or 추후 multi-URL endpoint)
          toast("다중 URL 분석은 추후 지원 — 첫 URL만 분석합니다", "error");
          result = await analyzeUrl(state.urls[0]);
          state.isAggregate = false;
        }
      } else {
        // record 모드 (단일 blob)
        const fname = `record-${Date.now()}.webm`;
        result = await analyzeFile(state.blob, fname);
        state.isAggregate = false;
      }
      state.result = result;
      stopAnalyzingAnimation();
      // 분석 애니메이션이 약간이라도 보이도록 최소 표시 시간 보장
      await delay(600);
      VMBTI_Frames.renderResult(result);
      showScreen("result");
      goToFrame(1);
      haptic([20, 80, 20]);
    } catch (err) {
      console.error("[analyze] failed:", err);
      stopAnalyzingAnimation();
      toast("분석 실패: " + (err.message || err), "error");
      showScreen("home");
    }
  });

  async function analyzeFile(blob, filename) {
    const form = new FormData();
    form.append("audio", blob, filename);
    const res = await fetch("/api/analyze", { method: "POST", body: form });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
    }
    return res.json();
  }
  async function analyzeAggregate(files) {
    const form = new FormData();
    for (const f of files) {
      form.append("audio", f, f.name);
    }
    const res = await fetch("/api/analyze_aggregate", { method: "POST", body: form });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
    }
    return res.json();
  }
  async function analyzeUrl(url) {
    const form = new FormData();
    form.append("url", url);
    const res = await fetch("/api/analyze_url", { method: "POST", body: form });
    if (!res.ok) {
      const text = await res.text();
      throw new Error(`HTTP ${res.status}: ${text.slice(0, 200)}`);
    }
    return res.json();
  }

  // ───────── 분석 중 애니메이션 ─────────
  let analyzingTimer = null;
  let analyzingStartTime = 0;
  const STEPS = [
    "100차원 스캔 중",
    "4축 점수 계산",
    "OR 논리 outlier 탐지",
    "9인 보컬리스트 매칭",
    "고유성 산출 (회사 헌법)",
    "5프레임 메시지 생성",
  ];
  function startAnalyzingAnimation() {
    analyzingStartTime = performance.now();
    const stepEl = document.getElementById("analyzingStep");
    const progEl = document.getElementById("progressBar");
    const spec = document.getElementById("analyzingSpectrum");

    // 스펙트럼 32개 막대 생성
    spec.innerHTML = "";
    for (let i = 0; i < 32; i++) {
      const s = document.createElement("span");
      s.style.height = (10 + Math.random() * 70) + "%";
      spec.appendChild(s);
    }
    const bars = spec.children;

    let stepIdx = 0;
    const totalDuration = 4000; // 4초 (서버 응답이 더 빠르면 일찍 멈춤)
    let lastBarUpdate = 0;

    function loop(now) {
      const elapsed = now - analyzingStartTime;
      const pct = Math.min(95, (elapsed / totalDuration) * 100);
      progEl.style.width = pct + "%";

      // 단계 텍스트 회전
      const newIdx = Math.min(STEPS.length - 1, Math.floor((elapsed / totalDuration) * STEPS.length));
      if (newIdx !== stepIdx) {
        stepIdx = newIdx;
        stepEl.style.opacity = "0";
        setTimeout(() => {
          stepEl.textContent = STEPS[stepIdx];
          stepEl.style.opacity = "1";
        }, 150);
      }

      // 스펙트럼 막대 랜덤 갱신 (50ms 간격)
      if (now - lastBarUpdate > 50) {
        for (let i = 0; i < bars.length; i++) {
          bars[i].style.height = (10 + Math.random() * 80) + "%";
        }
        lastBarUpdate = now;
      }

      analyzingTimer = requestAnimationFrame(loop);
    }
    analyzingTimer = requestAnimationFrame(loop);
  }
  function stopAnalyzingAnimation() {
    if (analyzingTimer) cancelAnimationFrame(analyzingTimer);
    document.getElementById("progressBar").style.width = "100%";
  }

  // ───────── 프레임 네비게이션 ─────────
  function goToFrame(n) {
    document.querySelectorAll(".frame").forEach((f) => {
      const num = Number(f.dataset.frame);
      f.setAttribute("data-active", num === n ? "true" : "false");
    });
    document.querySelectorAll(".frame-dot").forEach((d, i) => {
      const num = i + 1;
      d.classList.toggle("active", num === n);
      d.classList.toggle("visited", num < n);
    });
  }
  document.querySelectorAll(".frame-dot").forEach((d) => {
    d.addEventListener("click", () => { goToFrame(Number(d.dataset.frame)); haptic(8); });
  });
  document.querySelectorAll(".frame-next").forEach((b) => {
    b.addEventListener("click", () => { goToFrame(Number(b.dataset.next)); haptic(8); });
  });

  // ───────── 좌우 스와이프 — 프레임 이동 ─────────
  let touchStartX = 0;
  let touchStartY = 0;
  const framesTrack = document.getElementById("framesTrack");
  framesTrack.addEventListener("touchstart", (e) => {
    touchStartX = e.touches[0].clientX;
    touchStartY = e.touches[0].clientY;
  }, { passive: true });
  framesTrack.addEventListener("touchend", (e) => {
    const dx = e.changedTouches[0].clientX - touchStartX;
    const dy = e.changedTouches[0].clientY - touchStartY;
    if (Math.abs(dx) > 60 && Math.abs(dy) < 40) {
      const current = Number(
        document.querySelector('.frame[data-active="true"]')?.dataset.frame || 1
      );
      if (dx < 0 && current < 5) { goToFrame(current + 1); haptic(8); }
      if (dx > 0 && current > 1) { goToFrame(current - 1); haptic(8); }
    }
  }, { passive: true });

  // ───────── 깊은 분석 진입 / 복귀 ─────────
  document.getElementById("btnDeepDive").addEventListener("click", () => {
    showScreen("deep");
    haptic(12);
  });
  document.getElementById("btnDeepBack").addEventListener("click", () => {
    showScreen("result");
  });

  // ───────── 공유 (Web Share API + clipboard fallback) ─────────
  document.getElementById("btnShare").addEventListener("click", async () => {
    if (!state.result) return;
    const r = state.result;
    const view = r.aggregate || r;
    const reliabilityLine = r.aggregate
      ? `(${r.n_clips}개 클립, 신뢰도 ${r.reliability_tier})\n`
      : "";
    const shareText =
      `🎤 내 보컬 코드는 ${view.code}\n` +
      reliabilityLine +
      `고유성 점수: ${Math.round(view.uniqueness.score)} (${view.uniqueness.tier})\n` +
      `${view.frames["5_emotional"]}\n\n` +
      `#VOCALMBTI #璞玉문화`;
    const shareUrl = location.origin + "/";

    if (navigator.share) {
      try {
        await navigator.share({
          title: `VOCAL MBTI: ${r.code}`,
          text: shareText,
          url: shareUrl,
        });
        haptic(15);
      } catch (e) {
        if (e.name !== "AbortError") toast("공유 실패: " + e.message, "error");
      }
    } else {
      try {
        await navigator.clipboard.writeText(shareText + "\n" + shareUrl);
        toast("결과를 클립보드에 복사했습니다", "success");
        haptic(15);
      } catch (e) {
        toast("복사 실패: " + e.message, "error");
      }
    }
  });

  // ───────── JSON 다운로드 (깊은 분석 페이지) ─────────
  document.getElementById("btnDownloadJson").addEventListener("click", () => {
    if (!state.result) return;
    const blob = new Blob([JSON.stringify(state.result, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    const code = (state.result.aggregate && state.result.aggregate.code) || state.result.code;
    a.download = `vocal_mbti_${code}_${Date.now()}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
    haptic(12);
    toast("JSON 다운로드 완료", "success");
  });

  // ───────── 다시 분석 ─────────
  document.getElementById("btnRestart").addEventListener("click", () => {
    state.files = [];
    state.blob = null;
    state.urls = [];
    state.result = null;
    state.isAggregate = false;
    fileInput.value = "";
    urlInput.value = "";
    renderFileList();
    recorder.clear();
    updateCTA();
    showScreen("home");
    haptic(10);
  });

  // ───────── 시스템 정보 모달 ─────────
  const infoModal = document.getElementById("infoModal");
  document.getElementById("btnInfo").addEventListener("click", () => {
    infoModal.hidden = false;
    haptic(10);
  });
  document.getElementById("btnInfoClose").addEventListener("click", () => { infoModal.hidden = true; });
  infoModal.querySelector(".modal-backdrop").addEventListener("click", () => { infoModal.hidden = true; });

  // ───────── 헬스 체크 + 오프라인 배너 (디바운스 + 캐시 무력화) ─────────
  const offlineBanner = document.getElementById("offlineBanner");
  let _consecutiveFailures = 0;
  let _healthInFlight = false;

  function checkHealth() {
    if (_healthInFlight) return Promise.resolve(null);
    _healthInFlight = true;
    // 캐시 우회 + Service Worker 우회 (?_=timestamp 로 강제 신선)
    const url = `/api/health?_=${Date.now()}`;
    return fetch(url, {
      cache: "no-store",
      headers: { "Cache-Control": "no-cache, no-store", "Pragma": "no-cache" },
    })
      .then((r) => {
        if (!r.ok) throw new Error("HTTP " + r.status);
        return r.json();
      })
      .then((h) => {
        _consecutiveFailures = 0;
        state.backendMode = h.backend_mode;
        document.getElementById("infoMode").textContent =
          `백엔드 모드: ${h.backend_mode}` +
          (h.has_extractor ? " · 정식 추출기 활성"
           : h.has_librosa ? " · librosa 측정"
           : " · 시뮬레이션");
        offlineBanner.hidden = true;
        return true;
      })
      .catch((err) => {
        _consecutiveFailures += 1;
        console.warn(`[health] check failed (#${_consecutiveFailures}):`, err);
        // 연속 2회 실패해야 배너 표시 — 단발성 hiccup 무시
        if (_consecutiveFailures >= 2) {
          document.getElementById("infoMode").textContent = "백엔드 모드: 오프라인";
          offlineBanner.hidden = false;
        }
        return false;
      })
      .finally(() => { _healthInFlight = false; });
  }
  checkHealth();
  // 30초마다 재확인 (백그라운드)
  setInterval(checkHealth, 30000);
  // 탭 다시 보일 때 즉시 재확인
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") checkHealth();
  });
  // 배너 클릭 시 즉시 재검사
  offlineBanner.addEventListener("click", () => {
    _consecutiveFailures = 0;
    offlineBanner.hidden = true;
    checkHealth();
  });

  // ───────── Service Worker 등록 ─────────
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("/sw.js", { scope: "/" })
        .then((reg) => console.log("[sw] registered", reg.scope))
        .catch((err) => console.warn("[sw] register failed", err));
    });
  }

  // ───────── URL 파라미터 진입 (PWA 단축아이콘) ─────────
  const urlParams = new URLSearchParams(location.search);
  const action = urlParams.get("action");
  if (action === "record") {
    document.querySelector('[data-mode="record"]').click();
  } else if (action === "upload") {
    document.querySelector('[data-mode="upload"]').click();
  }

  // ───────── 유틸 ─────────
  function formatBytes(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(1) + " MB";
  }
  function delay(ms) { return new Promise((r) => setTimeout(r, ms)); }
  function haptic(pattern) {
    if (!navigator.vibrate) return;
    // Android는 짧은 vibration이 자연스러운 Material 햅틱과 비슷
    // iOS는 navigator.vibrate를 지원 안 함 (Apple 정책) — 그래도 시도
    if (isAndroid && typeof pattern === "number" && pattern < 5) pattern = 8;
    try { navigator.vibrate(pattern); } catch (_) {}
  }

  // 디버그용
  window.VMBTI = { state, showScreen, goToFrame };
})();
