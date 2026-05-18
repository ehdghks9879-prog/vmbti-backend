/**
 * recorder.js — 모바일 친화 보컬 레코더
 * ─────────────────────────────────────────────────
 * - MediaRecorder API + Web Audio API 분석기
 * - 실시간 파형 캔버스 그리기 (Retina 대응)
 * - 자동 30~120초 제한 (모바일 배터리/UX 최적화)
 * - 결과 Blob → window.VMBTI.recordedBlob 게시
 */

(function (global) {
  "use strict";

  const MAX_DURATION_SEC = 120; // 최대 2분
  const MIN_DURATION_SEC = 3;   // 최소 3초 권장
  const AUTO_STOP_AFTER  = 90;  // 90초 후 자동 안내

  class VocalRecorder {
    constructor({ canvas, timerEl, btnEl, hintEl, onState }) {
      this.canvas = canvas;
      this.timerEl = timerEl;
      this.btnEl = btnEl;
      this.hintEl = hintEl;
      this.onState = onState || (() => {});

      this.mediaRecorder = null;
      this.audioCtx = null;
      this.analyser = null;
      this.source = null;
      this.stream = null;
      this.chunks = [];
      this.startTime = 0;
      this.timerInterval = null;
      this.rafId = null;
      this.isRecording = false;
      this.lastBlob = null;

      this._setupCanvas();
      this._drawIdle();
    }

    _setupCanvas() {
      const dpr = window.devicePixelRatio || 1;
      const rect = this.canvas.getBoundingClientRect();
      // 너비/높이가 0이면 polling으로 재시도
      if (rect.width === 0) {
        requestAnimationFrame(() => this._setupCanvas());
        return;
      }
      this.canvas.width = rect.width * dpr;
      this.canvas.height = rect.height * dpr;
      this.ctx = this.canvas.getContext("2d");
      this.ctx.scale(dpr, dpr);
      this.cssW = rect.width;
      this.cssH = rect.height;
    }

    _drawIdle() {
      if (!this.ctx) return;
      this.ctx.clearRect(0, 0, this.cssW, this.cssH);
      // 평평한 라인 (idle)
      this.ctx.strokeStyle = "rgba(79, 209, 197, 0.25)";
      this.ctx.lineWidth = 1.5;
      this.ctx.beginPath();
      this.ctx.moveTo(0, this.cssH / 2);
      this.ctx.lineTo(this.cssW, this.cssH / 2);
      this.ctx.stroke();
    }

    async start() {
      if (this.isRecording) return;
      try {
        this.stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: false, // 보컬 분석엔 노이즈 억제 끄는 게 정확
            autoGainControl: false,
            channelCount: 1,
            sampleRate: 44100,
          },
        });

        // MediaRecorder MIME 자동 선택 (iOS Safari 호환)
        const mimeCandidates = [
          "audio/webm;codecs=opus",
          "audio/webm",
          "audio/mp4;codecs=mp4a.40.2",
          "audio/mp4",
          "audio/ogg;codecs=opus",
          "audio/wav",
        ];
        let chosenMime = "";
        for (const m of mimeCandidates) {
          if (typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(m)) {
            chosenMime = m;
            break;
          }
        }

        this.mediaRecorder = new MediaRecorder(this.stream, chosenMime ? { mimeType: chosenMime } : undefined);
        this.chunks = [];
        this.mediaRecorder.ondataavailable = (e) => {
          if (e.data && e.data.size > 0) this.chunks.push(e.data);
        };
        this.mediaRecorder.onstop = () => {
          const blob = new Blob(this.chunks, { type: chosenMime || "audio/webm" });
          this.lastBlob = blob;
          this.onState({ type: "stopped", blob, durationSec: this._elapsedSec() });
        };

        // Web Audio analyser — 파형 시각화
        this.audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        this.source = this.audioCtx.createMediaStreamSource(this.stream);
        this.analyser = this.audioCtx.createAnalyser();
        this.analyser.fftSize = 2048;
        this.analyser.smoothingTimeConstant = 0.6;
        this.source.connect(this.analyser);

        this.mediaRecorder.start(250);
        this.startTime = performance.now();
        this.isRecording = true;
        this.btnEl.classList.add("recording");
        this.hintEl.textContent = "녹음 중… 다시 탭하면 멈춥니다";
        this._startTimer();
        this._drawWaveform();
        this._maybeHaptic("start");
        this.onState({ type: "started" });
      } catch (err) {
        console.error("[recorder] start failed:", err);
        this.onState({ type: "error", error: err });
        this.hintEl.textContent = "마이크 권한이 필요합니다";
      }
    }

    stop() {
      if (!this.isRecording) return;
      const elapsed = this._elapsedSec();
      this.isRecording = false;
      this.btnEl.classList.remove("recording");
      try { this.mediaRecorder && this.mediaRecorder.stop(); } catch (_) {}
      try { this.stream && this.stream.getTracks().forEach((t) => t.stop()); } catch (_) {}
      if (this.audioCtx) {
        try { this.audioCtx.close(); } catch (_) {}
      }
      clearInterval(this.timerInterval);
      cancelAnimationFrame(this.rafId);
      this.audioCtx = null;
      this.analyser = null;
      this.source = null;
      this.stream = null;
      this._maybeHaptic("stop");
      if (elapsed < MIN_DURATION_SEC) {
        this.hintEl.textContent = `너무 짧습니다. ${MIN_DURATION_SEC}초 이상 녹음해주세요.`;
        this._drawIdle();
        return;
      }
      this.hintEl.textContent = `녹음 완료 (${this._formatTime(elapsed)}) — 분석 시작 버튼을 누르세요`;
    }

    toggle() { return this.isRecording ? this.stop() : this.start(); }

    _startTimer() {
      this.timerInterval = setInterval(() => {
        const e = this._elapsedSec();
        this.timerEl.textContent = this._formatTime(e);
        if (e >= MAX_DURATION_SEC) {
          this.stop();
          this.hintEl.textContent = `최대 ${MAX_DURATION_SEC}초까지만 녹음 가능합니다`;
        } else if (Math.floor(e) === AUTO_STOP_AFTER) {
          this.hintEl.textContent = "곧 자동 종료됩니다 (남은 30초)";
        }
      }, 100);
    }

    _drawWaveform() {
      if (!this.analyser) return;
      const buffer = new Uint8Array(this.analyser.fftSize);
      const ctx = this.ctx;
      const W = this.cssW;
      const H = this.cssH;

      const draw = () => {
        if (!this.isRecording) return;
        this.analyser.getByteTimeDomainData(buffer);
        ctx.clearRect(0, 0, W, H);

        // 배경 그라데이션 라인
        ctx.strokeStyle = "rgba(79, 209, 197, 0.08)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(0, H / 2);
        ctx.lineTo(W, H / 2);
        ctx.stroke();

        // 파형
        const grad = ctx.createLinearGradient(0, 0, W, 0);
        grad.addColorStop(0, "#4fd1c5");
        grad.addColorStop(0.5, "#2a9d8f");
        grad.addColorStop(1, "#9b5de5");
        ctx.strokeStyle = grad;
        ctx.lineWidth = 2;
        ctx.beginPath();

        const sliceWidth = W / buffer.length;
        let x = 0;
        for (let i = 0; i < buffer.length; i++) {
          const v = buffer[i] / 128.0;
          const y = (v * H) / 2;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
          x += sliceWidth;
        }
        ctx.lineTo(W, H / 2);
        ctx.stroke();

        // 글로우
        ctx.shadowColor = "rgba(79, 209, 197, 0.6)";
        ctx.shadowBlur = 8;
        ctx.stroke();
        ctx.shadowBlur = 0;

        this.rafId = requestAnimationFrame(draw);
      };
      draw();
    }

    _elapsedSec() { return Math.max(0, (performance.now() - this.startTime) / 1000); }

    _formatTime(sec) {
      const m = Math.floor(sec / 60).toString().padStart(2, "0");
      const s = Math.floor(sec % 60).toString().padStart(2, "0");
      return `${m}:${s}`;
    }

    _maybeHaptic(kind) {
      if (!navigator.vibrate) return;
      if (kind === "start") navigator.vibrate(15);
      else if (kind === "stop") navigator.vibrate([12, 60, 12]);
    }

    hasBlob() { return !!this.lastBlob; }
    getBlob() { return this.lastBlob; }
    clear() {
      this.lastBlob = null;
      this.chunks = [];
      this.timerEl.textContent = "00:00";
      this.hintEl.textContent = "탭하여 30초~2분 후렴구를 녹음하세요";
      this._drawIdle();
    }
  }

  global.VocalRecorder = VocalRecorder;
})(window);
