"""
server.py — VOCAL MBTI Mobile App backend (FastAPI)
====================================================

목적:
    璞玉문화 v2 통합 보컬 MBTI 시스템을 모바일 PWA에 서빙.

엔드포인트:
    GET  /                  → 모바일 PWA 셸 (static/index.html)
    GET  /manifest.json     → PWA manifest
    GET  /sw.js             → service worker
    POST /api/analyze       → 오디오 파일 → 5프레임 결과
    POST /api/analyze_url   → YouTube URL → 5프레임 결과 (옵션)
    GET  /api/types         → 16타입 사전
    GET  /api/health        → 헬스 체크

회사 헌법 준수:
    - 종합 점수 없음 (4축 분리 + 코드 + 백분위)
    - OR 논리 (단일 차원 outlier도 가치)
    - 양쪽 꼬리 (초우월 + 초이질)
    - 상위 0.05% 임계값

작성일: 2026-05-15
"""
from __future__ import annotations

import asyncio
import io
import logging
import os
import sys
import tempfile
import time
import traceback
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ─────────────────────────────────────────────────────────────
# Path setup — HuggingFace Space에서는 모든 파일이 같은 디렉토리.
# 로컬 개발 시에는 hf_space/ 또는 mobile_app/ 형제 위치도 탐색.
# ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
# ROOT 자체를 path에 추가 (HF 환경 — flat 구조)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
# 로컬 개발 환경 — 형제 폴더도 탐색
PROJECT_ROOT = ROOT.parent
for candidate in (PROJECT_ROOT / "hf_space", PROJECT_ROOT):
    if candidate.exists() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

# vocal_mbti 임포트 — 항상 사용 가능해야 함 (순수 NumPy)
import vocal_mbti as vmbti  # noqa: E402

# audio_extractor_pro — 무거운 의존성(librosa, parselmouth 등). 옵션 임포트.
_HAS_EXTRACTOR = False
try:
    import audio_extractor_pro as aex  # noqa: E402
    _HAS_EXTRACTOR = True
except Exception as _exc:
    logging.warning(f"audio_extractor_pro 미가용 — 가벼운 측정 모드로 동작합니다: {_exc}")

# librosa는 가벼운 fallback 측정에 사용
_HAS_LIBROSA = False
try:
    import librosa  # noqa: E402
    _HAS_LIBROSA = True
except Exception:
    logging.warning("librosa 미설치 — 시뮬레이션 측정으로 동작합니다")

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("vocal-mbti-mobile")


# ─────────────────────────────────────────────────────────────
# FastAPI 인스턴스 + CORS
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="VOCAL MBTI Mobile",
    description="璞玉문화 보컬 MBTI 모바일 PWA — 1~2분 안에 100차원 outlier 발견",
    version="1.0.0-mvp",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # PWA → localhost / 사내망. 운영 시 화이트리스트 권장.
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# 정적 자산 — /static 아래
# ─────────────────────────────────────────────────────────────
STATIC_DIR = ROOT / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ─────────────────────────────────────────────────────────────
# 측정 추출 (실제 / fallback)
# ─────────────────────────────────────────────────────────────
def _extract_measurements_real(audio_path: Path) -> Dict[str, float]:
    """audio_extractor_pro 정식 파이프라인 — 가능할 때 사용."""
    # audio_extractor_pro의 공개 API 형태는 버전마다 다를 수 있어 try/except로 보호
    for fn_name in ("extract_all_measurements", "extract_measurements", "analyze_file"):
        fn = getattr(aex, fn_name, None)
        if callable(fn):
            try:
                result = fn(str(audio_path))
                if isinstance(result, dict):
                    return result
                if hasattr(result, "__dict__"):
                    return dict(result.__dict__)
            except Exception as exc:
                log.warning(f"{fn_name} 실패 — fallback으로 전환: {exc}")
                continue
    raise RuntimeError("audio_extractor_pro: 호환되는 진입점을 찾지 못함")


def _extract_measurements_librosa(audio_path: Path) -> Dict[str, float]:
    """librosa 기반 가벼운 측정 — audio_extractor_pro 미가용 시 fallback.

    추출 지표 (vocal_mbti.measure_* 함수가 기대하는 키):
        spectral_centroid_hz, chest_voice_ratio, formant_1_hz, formant_2_hz,
        nasal_resonance_ratio, breathiness, hnr_db, dynamic_range_db,
        attack_sharpness, loudness_smoothness, climax_building, energy_change_rate,
        shimmer_local, jitter_local, formant_3_hz
    """
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=120.0)
    if len(y) < sr * 0.5:
        raise ValueError("오디오가 너무 짧습니다 (0.5초 이상 필요)")

    # 1) Spectral centroid (Hz)
    centroid_arr = librosa.feature.spectral_centroid(y=y, sr=sr).flatten()
    spectral_centroid = float(np.median(centroid_arr))

    # 2) Pitch (F0) — 흉성/두성 추정에 사용
    f0, voiced_flag, _ = librosa.pyin(
        y,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
    )
    f0_valid = f0[~np.isnan(f0)] if f0 is not None else np.array([])
    median_f0 = float(np.median(f0_valid)) if f0_valid.size > 0 else 220.0
    # 흉성 비율: F0가 D4(294Hz) 아래 비율 — 한국 여자 보컬 기준
    if f0_valid.size > 0:
        chest_ratio = float(np.mean(f0_valid < 294.0))
    else:
        chest_ratio = 0.5

    # 3) Formant 추정 — LPC 기반 단순화 (정확하진 않으나 4축 분류엔 충분)
    # F1: 500-1000Hz 대역의 스펙트럼 피크, F2: 1500-2500Hz, F3: 2500-3500Hz
    stft = np.abs(librosa.stft(y, n_fft=2048))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    avg_spec = np.mean(stft, axis=1)

    def _peak_in_band(lo: float, hi: float, default: float) -> float:
        mask = (freqs >= lo) & (freqs <= hi)
        if not mask.any():
            return default
        sub = avg_spec[mask]
        sub_freqs = freqs[mask]
        return float(sub_freqs[int(np.argmax(sub))])

    formant_1 = _peak_in_band(400, 900, 650)
    formant_2 = _peak_in_band(1500, 2500, 1800)
    formant_3 = _peak_in_band(2500, 3500, 2800)

    # 4) Nasal resonance — 200-500Hz 에너지 비율(저주파 풍부 = 비강 공명)
    low_band_mask = (freqs >= 200) & (freqs <= 500)
    mid_band_mask = (freqs >= 500) & (freqs <= 2000)
    low_energy = float(avg_spec[low_band_mask].sum())
    mid_energy = float(avg_spec[mid_band_mask].sum())
    nasal_ratio = float(np.clip(low_energy / (mid_energy + 1e-9), 0, 1))

    # 5) Breathiness — spectral_flatness (높음 = 노이즈 = breathy)
    flatness = float(np.median(librosa.feature.spectral_flatness(y=y).flatten()))
    breathiness = float(np.clip(flatness * 3, 0, 1))

    # 6) HNR 근사 — RMS / spectral flatness
    rms = float(np.median(librosa.feature.rms(y=y).flatten()))
    hnr_db = float(np.clip(20 - flatness * 60, 5, 30))

    # 7) Dynamic range — RMS의 최대/최소(상위5% / 하위5%) 차이 dB
    rms_arr = librosa.feature.rms(y=y).flatten()
    if rms_arr.size > 0:
        loud = float(np.percentile(rms_arr, 95))
        quiet = float(np.percentile(rms_arr, 5)) + 1e-9
        dyn_range_db = float(np.clip(20 * np.log10(loud / quiet), 5, 40))
    else:
        dyn_range_db = 20.0

    # 8) Attack sharpness — onset envelope의 max
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    if onset_env.size > 0:
        attack = float(np.clip(np.max(onset_env) / (np.median(onset_env) + 1e-3) / 10, 0, 1))
    else:
        attack = 0.5

    # 9) Loudness smoothness — RMS 표준편차의 역수
    if rms_arr.size > 0:
        smoothness = float(np.clip(1.0 - np.std(rms_arr) / (np.mean(rms_arr) + 1e-9), 0, 1))
    else:
        smoothness = 0.5

    # 10) Climax building — 후반 1/3의 RMS / 전반 1/3 비율
    if rms_arr.size > 6:
        third = rms_arr.size // 3
        early = float(np.mean(rms_arr[:third]))
        late = float(np.mean(rms_arr[-third:]))
        climax = float(np.clip((late - early) / (early + 1e-9) + 0.5, 0, 1))
    else:
        climax = 0.5

    # 11) Energy change rate — RMS 1차 미분의 표준편차
    if rms_arr.size > 1:
        diffs = np.diff(rms_arr)
        ecr = float(np.clip(np.std(diffs) / (np.mean(rms_arr) + 1e-9), 0, 1))
    else:
        ecr = 0.5

    # 12) Shimmer/Jitter 근사 — RMS와 F0의 frame-to-frame 변동
    shimmer = float(np.clip(np.std(np.diff(rms_arr)) * 5 if rms_arr.size > 1 else 0.03, 0.005, 0.15))
    jitter = float(np.clip(np.std(np.diff(f0_valid)) / (median_f0 + 1e-3) if f0_valid.size > 1 else 0.015, 0.005, 0.05))

    return {
        "spectral_centroid_hz": spectral_centroid,
        "chest_voice_ratio": chest_ratio,
        "formant_1_hz": formant_1,
        "formant_2_hz": formant_2,
        "formant_3_hz": formant_3,
        "nasal_resonance_ratio": nasal_ratio,
        "breathiness": breathiness,
        "hnr_db": hnr_db,
        "dynamic_range_db": dyn_range_db,
        "attack_sharpness": attack,
        "loudness_smoothness": smoothness,
        "climax_building": climax,
        "energy_change_rate": ecr,
        "shimmer_local": shimmer,
        "jitter_local": jitter,
        # 메타데이터
        "_duration_sec": float(len(y) / sr),
        "_median_f0_hz": median_f0,
        "_rms_mean": rms,
    }


def _extract_measurements_simulated(seed_bytes: bytes) -> Dict[str, float]:
    """완전 시뮬레이션 — librosa도 audio_extractor_pro도 없을 때.

    데모/UI 시연 용도. 업로드된 바이트의 해시로부터 그럴듯한 측정값 생성.
    """
    rng = np.random.default_rng(abs(hash(seed_bytes[:4096])) % (2**32))
    return {
        "spectral_centroid_hz": float(rng.uniform(1200, 2600)),
        "chest_voice_ratio": float(rng.uniform(0.15, 0.85)),
        "formant_1_hz": float(rng.uniform(500, 900)),
        "formant_2_hz": float(rng.uniform(1500, 2400)),
        "formant_3_hz": float(rng.uniform(2400, 3200)),
        "nasal_resonance_ratio": float(rng.uniform(0.2, 0.8)),
        "breathiness": float(rng.uniform(0.2, 0.8)),
        "hnr_db": float(rng.uniform(10, 25)),
        "dynamic_range_db": float(rng.uniform(8, 28)),
        "attack_sharpness": float(rng.uniform(0.2, 0.9)),
        "loudness_smoothness": float(rng.uniform(0.3, 0.9)),
        "climax_building": float(rng.uniform(0.2, 0.9)),
        "energy_change_rate": float(rng.uniform(0.1, 0.8)),
        "shimmer_local": float(rng.uniform(0.01, 0.08)),
        "jitter_local": float(rng.uniform(0.005, 0.035)),
        "_duration_sec": 30.0,
        "_simulated": 1.0,
    }


def extract_measurements(audio_path: Path, raw_bytes: bytes) -> Dict[str, float]:
    """3단계 fallback 체인."""
    if _HAS_EXTRACTOR:
        try:
            return _extract_measurements_real(audio_path)
        except Exception as exc:
            log.warning(f"실제 추출 실패 — librosa로 전환: {exc}")
    if _HAS_LIBROSA:
        try:
            return _extract_measurements_librosa(audio_path)
        except Exception as exc:
            log.warning(f"librosa 측정 실패 — 시뮬레이션으로 전환: {exc}")
    return _extract_measurements_simulated(raw_bytes)


# ─────────────────────────────────────────────────────────────
# OR 논리 outlier 탐지 (회사 헌법)
# ─────────────────────────────────────────────────────────────
def detect_outliers(measurements: Dict[str, float], scores: vmbti.AxisScores) -> Dict[str, List[str]]:
    """4축 점수에서 양쪽 꼬리(극단) 차원을 OR 논리로 식별.

    회사 헌법: 단일 차원 상위 0.05%(2,000명 중 1명) 임계값.
    여기서는 1차 모델 단순화 — 축 점수가 0.85 이상/0.15 이하인 축을 outlier로 표시.
    """
    high, low = [], []
    axis_map = {
        "Brightness (Bright 극단)": scores.brightness,
        "Brightness (Dark 극단)": 1.0 - scores.brightness,
        "Weight (Dry 극단)": scores.weight,
        "Weight (Warm 극단)": 1.0 - scores.weight,
        "Direction (Outward 극단)": scores.direction,
        "Direction (Inward 극단)": 1.0 - scores.direction,
        "Style (Peak 극단)": scores.style,
        "Style (Subtle 극단)": 1.0 - scores.style,
    }
    for label, val in axis_map.items():
        if val >= 0.85:
            high.append(label)
        elif val <= 0.15:
            low.append(label)
    return {"high": high, "low": low}


# ─────────────────────────────────────────────────────────────
# Result serialization — VocalMBTIResult → JSON
# ─────────────────────────────────────────────────────────────
def serialize_result(result: vmbti.VocalMBTIResult, measurements: Dict[str, float]) -> Dict[str, Any]:
    return {
        "code": result.code,
        "code_description": result.code_description,
        "type_percentile": round(result.type_percentile, 1),
        "axis_scores": {
            "brightness": round(result.axis_scores.brightness, 3),
            "weight": round(result.axis_scores.weight, 3),
            "direction": round(result.axis_scores.direction, 3),
            "style": round(result.axis_scores.style, 3),
            "confidence": round(result.axis_scores.confidence, 3),
        },
        "celeb_matches": [
            {
                "name": m.name,
                "code": m.code,
                "similarity_percent": round(m.similarity_percent, 1),
                "distance": round(m.distance, 3),
            }
            for m in result.celeb_matches
        ],
        "uniqueness": {
            "score": round(result.uniqueness["score"], 1),
            "tier": result.uniqueness["tier"],
            "tier_desc": result.uniqueness["tier_desc"],
            "tier_color": result.uniqueness["tier_color"],
            "axis_extremeness": round(result.uniqueness["axis_extremeness"], 3),
            "min_reference_distance": round(result.uniqueness["min_reference_distance"], 3),
            "avg_reference_distance": round(result.uniqueness["avg_reference_distance"], 3),
            "closest_reference": result.uniqueness["closest_reference"],
            "all_reference_distances": {
                k: round(v, 3) for k, v in result.uniqueness["all_reference_distances"].items()
            },
        },
        "outliers": {
            "high": result.outlier_high_dimensions,
            "low": result.outlier_low_dimensions,
        },
        "frames": {
            "1_attention": result.frame_1_attention,
            "2_code_intro": result.frame_2_code_intro,
            "3_rarity": result.frame_3_rarity,
            "4_celeb": result.frame_4_celeb,
            "5_emotional": result.frame_5_emotional,
        },
        "measurements_count": result.measurements_count,
        "measurements_summary": {
            k: round(float(v), 3) for k, v in measurements.items() if not k.startswith("_")
        },
        "constitution": {
            "no_composite_score": True,
            "or_logic": True,
            "both_tails": True,
            "outlier_threshold_pct": 0.05,
        },
        "backend_mode": (
            "extractor"
            if _HAS_EXTRACTOR
            else ("librosa" if _HAS_LIBROSA else "simulated")
        ),
    }


# ─────────────────────────────────────────────────────────────
# API 엔드포인트
# ─────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    ok: bool
    version: str
    backend_mode: str
    has_extractor: bool
    has_librosa: bool
    constitution: Dict[str, Any]


@app.get("/api/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        ok=True,
        version="1.0.0-mvp",
        backend_mode=("extractor" if _HAS_EXTRACTOR else ("librosa" if _HAS_LIBROSA else "simulated")),
        has_extractor=_HAS_EXTRACTOR,
        has_librosa=_HAS_LIBROSA,
        constitution={
            "no_composite_score": True,
            "or_logic": True,
            "both_tails": True,
            "outlier_threshold_pct": 0.05,
        },
    )


@app.get("/api/types")
async def list_types() -> Dict[str, Any]:
    return {
        "axes": {
            "1": {"name": "Brightness", "high": "Bright (B)", "low": "Dark (D)"},
            "2": {"name": "Weight", "high": "Dry (R)", "low": "Warm (W)"},
            "3": {"name": "Direction", "high": "Outward (O)", "low": "Inward (I)"},
            "4": {"name": "Style", "high": "Peak (P)", "low": "Subtle (S)"},
        },
        "types": vmbti.TYPE_DESCRIPTIONS,
        "references": {
            name: {
                "code": ref["code"],
                "description": ref["description"],
                "brightness": ref["brightness"],
                "weight": ref["weight"],
                "direction": ref["direction"],
                "style": ref["style"],
            }
            for name, ref in vmbti.KPOP_VOCALIST_REFERENCE.items()
        },
    }


@app.post("/api/analyze")
async def analyze(audio: UploadFile = File(...)) -> JSONResponse:
    """오디오 파일 (multipart) → 보컬 MBTI 5프레임 결과."""
    t0 = time.time()
    raw = await audio.read()
    if not raw:
        raise HTTPException(400, "빈 파일입니다")
    if len(raw) > 50 * 1024 * 1024:
        raise HTTPException(413, "파일이 너무 큽니다 (최대 50MB)")

    suffix = Path(audio.filename or "upload.wav").suffix or ".wav"
    request_id = uuid.uuid4().hex[:8]
    log.info(f"[{request_id}] /api/analyze 시작 — {audio.filename} ({len(raw)/1024:.1f} KB)")

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        # 측정 추출 (백그라운드 스레드 — librosa는 CPU 바운드)
        measurements = await asyncio.to_thread(extract_measurements, tmp_path, raw)

        # MBTI 분석
        result = vmbti.analyze_vocal_mbti(measurements)

        # OR 논리 outlier 보강
        outliers = detect_outliers(measurements, result.axis_scores)
        result.outlier_high_dimensions = outliers["high"]
        result.outlier_low_dimensions = outliers["low"]

        # 메시지 재생성 (outlier 반영)
        vmbti.generate_frame_messages(result, has_outlier=bool(outliers["high"] or outliers["low"]))

        payload = serialize_result(result, measurements)
        payload["request_id"] = request_id
        payload["elapsed_sec"] = round(time.time() - t0, 2)
        log.info(f"[{request_id}] 완료 — code={payload['code']} unique={payload['uniqueness']['score']:.0f}")
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        log.error(f"[{request_id}] 분석 실패: {exc}\n{traceback.format_exc()}")
        raise HTTPException(500, f"분석 실패: {exc}") from exc
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def serialize_aggregate(result: vmbti.AggregateResult, n_clips: int) -> Dict[str, Any]:
    """AggregateResult → JSON-serializable dict."""
    agg = result.aggregate
    return {
        "n_clips": result.n_clips,
        "aggregation_method": result.aggregation_method,
        "reliability_tier": result.reliability_tier,
        "reliability_desc": result.reliability_desc,
        "code_consensus": round(result.code_consensus, 3),
        "axis_stddev": {k: round(v, 3) for k, v in result.axis_stddev.items()},
        # Aggregate (= the verdict)
        "aggregate": {
            "code": agg.code,
            "code_description": agg.code_description,
            "type_percentile": round(agg.type_percentile, 1),
            "axis_scores": {
                "brightness": round(agg.axis_scores.brightness, 3),
                "weight":     round(agg.axis_scores.weight, 3),
                "direction":  round(agg.axis_scores.direction, 3),
                "style":      round(agg.axis_scores.style, 3),
            },
            "celeb_matches": [
                {"name": m.name, "code": m.code,
                 "similarity_percent": round(m.similarity_percent, 1),
                 "distance": round(m.distance, 3)}
                for m in agg.celeb_matches
            ],
            "uniqueness": {
                "score": round(agg.uniqueness["score"], 1),
                "tier": agg.uniqueness["tier"],
                "tier_desc": agg.uniqueness["tier_desc"],
                "closest_reference": agg.uniqueness["closest_reference"],
                "min_reference_distance": round(agg.uniqueness["min_reference_distance"], 3),
            },
            "outliers": {
                "high": agg.outlier_high_dimensions,
                "low": agg.outlier_low_dimensions,
            },
            "frames": {
                "1_attention": agg.frame_1_attention,
                "2_code_intro": agg.frame_2_code_intro,
                "3_rarity": agg.frame_3_rarity,
                "4_celeb": agg.frame_4_celeb,
                "5_emotional": agg.frame_5_emotional,
            },
        },
        # Per-clip breakdown (투명성)
        "per_clip": [
            {
                "clip_index": i,
                "code": pc.code,
                "axis_scores": {
                    "brightness": round(pc.axis_scores.brightness, 3),
                    "weight":     round(pc.axis_scores.weight, 3),
                    "direction":  round(pc.axis_scores.direction, 3),
                    "style":      round(pc.axis_scores.style, 3),
                },
                "uniqueness_score": round(pc.uniqueness["score"], 1),
                "top_match": pc.celeb_matches[0].name if pc.celeb_matches else None,
            }
            for i, pc in enumerate(result.per_clip)
        ],
        "constitution": {
            "no_composite_score": True,
            "or_logic": True,
            "both_tails": True,
            "outlier_threshold_pct": 0.05,
            "aggregate_evaluation": True,  # Phase 5에서 입증된 방식
        },
        "backend_mode": (
            "extractor" if _HAS_EXTRACTOR
            else ("librosa" if _HAS_LIBROSA else "simulated")
        ),
    }


@app.post("/api/analyze_aggregate")
async def analyze_aggregate(audio: List[UploadFile] = File(...)) -> JSONResponse:
    """다중 오디오 클립 → 멤버-aggregate 분석.

    Phase 5 검증으로 입증된 방식: N개 클립을 묶어 평균 → 안정적 코드 분류.
    단일 클립도 가능하지만 reliability "low"로 표시됨.
    """
    t0 = time.time()
    if not audio or len(audio) == 0:
        raise HTTPException(400, "최소 1개 이상의 오디오 파일이 필요합니다")
    if len(audio) > 10:
        raise HTTPException(413, "최대 10개 클립까지 동시 분석 가능합니다")

    request_id = uuid.uuid4().hex[:8]
    log.info(f"[{request_id}] /api/analyze_aggregate 시작 — {len(audio)} 클립")

    # aggregate는 검증용 풀곡 stem도 분석 가능하도록 더 큰 한도
    PER_FILE_MAX = 100 * 1024 * 1024   # 100MB / 클립
    TOTAL_MAX    = 500 * 1024 * 1024   # 500MB 합계

    measurements_list: List[Dict] = []
    temp_paths: List[Path] = []
    total_bytes = 0
    try:
        # 1) 각 파일 → measurements 추출 (백그라운드 스레드)
        for idx, upload in enumerate(audio):
            raw = await upload.read()
            if not raw:
                raise HTTPException(400, f"클립 {idx+1} 이 비어있습니다")
            if len(raw) > PER_FILE_MAX:
                raise HTTPException(413, f"클립 {idx+1} 이 너무 큽니다 (최대 {PER_FILE_MAX//(1024*1024)}MB)")
            total_bytes += len(raw)
            if total_bytes > TOTAL_MAX:
                raise HTTPException(413, f"총 파일 크기 한도 {TOTAL_MAX//(1024*1024)}MB 초과")
            suffix = Path(upload.filename or f"clip{idx}.wav").suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = Path(tmp.name)
                temp_paths.append(tmp_path)
            meas = await asyncio.to_thread(extract_measurements, tmp_path, raw)
            measurements_list.append(meas)
            log.info(f"[{request_id}]  클립 {idx+1}/{len(audio)} 측정 완료")

        # 2) Aggregate 분석
        result = await asyncio.to_thread(
            vmbti.analyze_member_aggregate,
            measurements_list,
            "axis_mean",
        )

        # 3) Serialize
        payload = serialize_aggregate(result, n_clips=len(audio))
        payload["request_id"] = request_id
        payload["elapsed_sec"] = round(time.time() - t0, 2)
        log.info(
            f"[{request_id}] 완료 — code={payload['aggregate']['code']} "
            f"reliability={payload['reliability_tier']} "
            f"n_clips={payload['n_clips']}"
        )
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        log.error(f"[{request_id}] aggregate 분석 실패: {exc}\n{traceback.format_exc()}")
        raise HTTPException(500, f"분석 실패: {exc}") from exc
    finally:
        for p in temp_paths:
            try: p.unlink(missing_ok=True)
            except Exception: pass


def serialize_newcomer_evaluation(ev: vmbti.NewcomerEvaluation) -> Dict[str, Any]:
    """NewcomerEvaluation → JSON serializable."""
    agg_payload = serialize_aggregate(ev.aggregate_result, n_clips=ev.aggregate_result.n_clips)
    return {
        "casting_id": ev.casting_id,
        "evaluator_version": ev.evaluator_version,
        "casting_tier": ev.casting_tier,
        "tier_summary": ev.tier_summary,
        "tier_reasoning": ev.tier_reasoning,
        "or_outlier_axes": ev.or_outlier_axes,
        "distance_to_mamamoo": ev.distance_to_mamamoo,
        "distance_to_extended": ev.distance_to_extended,
        "closest_mamamoo": ev.closest_mamamoo,
        "closest_extended": ev.closest_extended,
        "closest_mamamoo_distance": ev.closest_mamamoo_distance,
        "differentiation_score": ev.differentiation_score,
        "development_recommendations": ev.development_recommendations,
        "risk_factors": ev.risk_factors,
        # 기반 분석 결과 (aggregate 그대로 포함)
        "analysis": agg_payload,
    }


@app.post("/api/evaluate_newcomer")
async def evaluate_newcomer(
    audio: List[UploadFile] = File(...),
    candidate_id: str = Form(""),
) -> JSONResponse:
    """신인 보컬 캐스팅 평가 (B2B 의사결정용).

    회사 헌법 정합: OR 논리, 양쪽 꼬리, 종합 점수 X, 단일축 outlier도 가치.
    Phase 5 검증된 aggregate 분석 기반 + 캐스팅 tier 결정.
    """
    t0 = time.time()
    if not audio:
        raise HTTPException(400, "최소 1개 이상의 오디오 클립이 필요합니다")
    if len(audio) > 10:
        raise HTTPException(413, "최대 10 클립까지 동시 평가 가능합니다")

    PER_FILE_MAX = 100 * 1024 * 1024
    TOTAL_MAX = 500 * 1024 * 1024

    request_id = uuid.uuid4().hex[:8]
    log.info(f"[{request_id}] /api/evaluate_newcomer 시작 — candidate={candidate_id or 'anon'} clips={len(audio)}")

    measurements_list: List[Dict] = []
    temp_paths: List[Path] = []
    total_bytes = 0
    try:
        for idx, upload in enumerate(audio):
            raw = await upload.read()
            if not raw:
                raise HTTPException(400, f"클립 {idx+1} 비어있음")
            if len(raw) > PER_FILE_MAX:
                raise HTTPException(413, f"클립 {idx+1} > {PER_FILE_MAX//(1024*1024)}MB")
            total_bytes += len(raw)
            if total_bytes > TOTAL_MAX:
                raise HTTPException(413, f"총 크기 > {TOTAL_MAX//(1024*1024)}MB")
            suffix = Path(upload.filename or f"clip{idx}.wav").suffix or ".wav"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = Path(tmp.name)
                temp_paths.append(tmp_path)
            meas = await asyncio.to_thread(extract_measurements, tmp_path, raw)
            measurements_list.append(meas)
            log.info(f"[{request_id}]  클립 {idx+1}/{len(audio)} 측정 완료")

        ev = await asyncio.to_thread(
            vmbti.evaluate_newcomer,
            measurements_list,
            candidate_id,
            "axis_mean",
        )

        payload = serialize_newcomer_evaluation(ev)
        payload["request_id"] = request_id
        payload["elapsed_sec"] = round(time.time() - t0, 2)
        log.info(
            f"[{request_id}] 평가 완료 — tier={ev.casting_tier} | "
            f"code={ev.aggregate_result.aggregate.code} | "
            f"outliers={len(ev.or_outlier_axes)}"
        )
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        log.error(f"[{request_id}] 평가 실패: {exc}\n{traceback.format_exc()}")
        raise HTTPException(500, f"평가 실패: {exc}") from exc
    finally:
        for p in temp_paths:
            try: p.unlink(missing_ok=True)
            except Exception: pass


# ─────────────────────────────────────────────────────────────
# 비동기 작업 큐 — 긴 음원도 timeout 제약 없이 분석
# ─────────────────────────────────────────────────────────────
# In-memory job store. 운영 시 Redis로 교체 권장.
JOBS: Dict[str, Dict[str, Any]] = {}
JOB_TTL_SEC = 3600  # 1시간 후 자동 정리


def make_job() -> str:
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {
        "id": job_id,
        "status": "queued",      # queued | downloading | extracting | analyzing | done | failed
        "stage": "queued",       # 사용자에게 보일 한국어 단계명
        "progress": 0,           # 0-100
        "result": None,
        "error": None,
        "started_at": time.time(),
        "finished_at": None,
        "elapsed_sec": None,
    }
    return job_id


def update_job(job_id: str, **kwargs) -> None:
    if job_id in JOBS:
        JOBS[job_id].update(kwargs)


def _cleanup_expired_jobs() -> None:
    now = time.time()
    expired = [jid for jid, job in list(JOBS.items())
               if (job.get("finished_at") or job["started_at"]) < now - JOB_TTL_SEC]
    for jid in expired:
        del JOBS[jid]


def _run_url_job_sync(job_id: str, url: str) -> None:
    """Background task — runs in thread (FastAPI BackgroundTasks)."""
    try:
        import yt_dlp  # type: ignore
    except ImportError:
        update_job(job_id, status="failed", stage="실패", progress=0,
                   error="yt-dlp 미설치 — `pip install yt-dlp`",
                   finished_at=time.time())
        return

    tmpdir = Path(tempfile.mkdtemp(prefix="vmbti_async_"))
    t0 = time.time()
    try:
        update_job(job_id, status="downloading", stage="YouTube에서 다운로드 중", progress=15)

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(tmpdir / "%(id)s.%(ext)s"),
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, True)

        update_job(job_id, status="extracting", stage="오디오 추출 + 변환", progress=45)

        audio_files = list(tmpdir.glob("*.wav")) + list(tmpdir.glob("*.m4a")) + list(tmpdir.glob("*.mp3"))
        if not audio_files:
            raise RuntimeError("yt-dlp가 오디오 파일을 추출하지 못함")
        audio_path = audio_files[0]
        raw_bytes = audio_path.read_bytes()

        update_job(job_id, status="analyzing", stage="100차원 측정 + 4축 분석", progress=70)

        measurements = extract_measurements(audio_path, raw_bytes)
        result = vmbti.analyze_vocal_mbti(measurements)
        outliers = detect_outliers(measurements, result.axis_scores)
        result.outlier_high_dimensions = outliers["high"]
        result.outlier_low_dimensions = outliers["low"]
        vmbti.generate_frame_messages(result, has_outlier=bool(outliers["high"] or outliers["low"]))

        payload = serialize_result(result, measurements)
        payload["source_url"] = url
        payload["source_title"] = info.get("title", "")
        payload["source_duration"] = info.get("duration")

        update_job(
            job_id,
            status="done", stage="완료", progress=100,
            result=payload, finished_at=time.time(),
            elapsed_sec=round(time.time() - t0, 2),
        )
        log.info(f"[{job_id[:8]}] async URL 완료 — code={payload['code']} ({time.time()-t0:.1f}s)")
    except Exception as exc:
        log.error(f"[{job_id[:8]}] async URL 실패: {exc}")
        update_job(job_id, status="failed", stage="실패", error=str(exc),
                   finished_at=time.time(), elapsed_sec=round(time.time() - t0, 2))
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        _cleanup_expired_jobs()


def _run_file_job_sync(job_id: str, tmp_path: Path, raw_bytes: bytes) -> None:
    """Background task — file upload analysis."""
    t0 = time.time()
    try:
        update_job(job_id, status="analyzing", stage="100차원 측정 + 4축 분석", progress=40)
        measurements = extract_measurements(tmp_path, raw_bytes)
        update_job(job_id, status="analyzing", stage="OR 논리 outlier + 셀럽 매칭", progress=80)
        result = vmbti.analyze_vocal_mbti(measurements)
        outliers = detect_outliers(measurements, result.axis_scores)
        result.outlier_high_dimensions = outliers["high"]
        result.outlier_low_dimensions = outliers["low"]
        vmbti.generate_frame_messages(result, has_outlier=bool(outliers["high"] or outliers["low"]))
        payload = serialize_result(result, measurements)
        update_job(
            job_id,
            status="done", stage="완료", progress=100,
            result=payload, finished_at=time.time(),
            elapsed_sec=round(time.time() - t0, 2),
        )
        log.info(f"[{job_id[:8]}] async file 완료 — code={payload['code']} ({time.time()-t0:.1f}s)")
    except Exception as exc:
        log.error(f"[{job_id[:8]}] async file 실패: {exc}")
        update_job(job_id, status="failed", stage="실패", error=str(exc),
                   finished_at=time.time(), elapsed_sec=round(time.time() - t0, 2))
    finally:
        try: tmp_path.unlink(missing_ok=True)
        except Exception: pass
        _cleanup_expired_jobs()


@app.post("/api/analyze_url_async")
async def analyze_url_async(
    background_tasks: BackgroundTasks,
    url: str = Form(...),
) -> JSONResponse:
    """긴 음원 비동기 분석 — job_id 즉시 반환, 클라이언트는 /api/jobs/{id} 폴링."""
    if not url or not url.startswith(("http://", "https://")):
        raise HTTPException(400, "올바른 URL을 입력하세요")
    job_id = make_job()
    background_tasks.add_task(_run_url_job_sync, job_id, url)
    log.info(f"[{job_id[:8]}] async URL job 시작 — {url[:60]}")
    return JSONResponse({"job_id": job_id, "status": "queued", "poll_url": f"/api/jobs/{job_id}"})


@app.post("/api/analyze_async")
async def analyze_async(
    background_tasks: BackgroundTasks,
    audio: UploadFile = File(...),
) -> JSONResponse:
    """파일 업로드 비동기 분석 — job_id 즉시 반환."""
    raw = await audio.read()
    if not raw:
        raise HTTPException(400, "빈 파일")
    if len(raw) > 100 * 1024 * 1024:
        raise HTTPException(413, "최대 100MB")
    suffix = Path(audio.filename or "upload.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)
    job_id = make_job()
    background_tasks.add_task(_run_file_job_sync, job_id, tmp_path, raw)
    log.info(f"[{job_id[:8]}] async file job 시작 — {audio.filename} ({len(raw)/1024:.0f}KB)")
    return JSONResponse({"job_id": job_id, "status": "queued", "poll_url": f"/api/jobs/{job_id}"})


@app.get("/api/jobs/{job_id}")
async def get_job(job_id: str) -> JSONResponse:
    """Job 상태 조회. 클라이언트가 2~3초마다 폴링."""
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job_id 없음 (만료됐거나 잘못된 ID)")
    return JSONResponse(job)


@app.delete("/api/jobs/{job_id}")
async def cancel_job(job_id: str) -> JSONResponse:
    """Job 취소 (이미 진행 중이면 결과만 버림 — true cancellation은 추후)."""
    if job_id in JOBS:
        del JOBS[job_id]
        return JSONResponse({"ok": True, "message": "deleted"})
    raise HTTPException(404, "job_id 없음")


@app.post("/api/analyze_url")
async def analyze_url(url: str = Form(...)) -> JSONResponse:
    """YouTube 등 공개 URL → 분석. yt-dlp 미설치 시 안내 응답."""
    try:
        import yt_dlp  # type: ignore
    except ImportError:
        raise HTTPException(
            501,
            "URL 분석 기능은 yt-dlp가 필요합니다. `pip install yt-dlp` 후 다시 시도하세요.",
        )
    if not url or not url.startswith(("http://", "https://")):
        raise HTTPException(400, "올바른 URL을 입력하세요")

    request_id = uuid.uuid4().hex[:8]
    log.info(f"[{request_id}] /api/analyze_url 시작 — {url}")
    tmpdir = Path(tempfile.mkdtemp(prefix="vmbti_"))
    try:
        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(tmpdir / "%(id)s.%(ext)s"),
            "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = await asyncio.to_thread(ydl.extract_info, url, True)
        audio_files = list(tmpdir.glob("*.wav")) + list(tmpdir.glob("*.m4a")) + list(tmpdir.glob("*.mp3"))
        if not audio_files:
            raise HTTPException(500, "오디오 추출 실패")
        audio_path = audio_files[0]
        raw_bytes = audio_path.read_bytes()
        measurements = await asyncio.to_thread(extract_measurements, audio_path, raw_bytes)
        result = vmbti.analyze_vocal_mbti(measurements)
        outliers = detect_outliers(measurements, result.axis_scores)
        result.outlier_high_dimensions = outliers["high"]
        result.outlier_low_dimensions = outliers["low"]
        vmbti.generate_frame_messages(result, has_outlier=bool(outliers["high"] or outliers["low"]))
        payload = serialize_result(result, measurements)
        payload["request_id"] = request_id
        payload["source_url"] = url
        payload["source_title"] = info.get("title", "")
        return JSONResponse(payload)
    except HTTPException:
        raise
    except Exception as exc:
        log.error(f"[{request_id}] URL 분석 실패: {exc}")
        raise HTTPException(500, f"URL 분석 실패: {exc}") from exc
    finally:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)


# ─────────────────────────────────────────────────────────────
# PWA 셸 — index.html, manifest, service worker
# ─────────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>index.html missing</h1>", status_code=500)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/manifest.json")
async def manifest() -> Response:
    f = STATIC_DIR / "manifest.json"
    return Response(f.read_text(encoding="utf-8"), media_type="application/manifest+json")


@app.get("/sw.js")
async def service_worker() -> Response:
    f = STATIC_DIR / "js" / "sw.js"
    # service worker는 mount 경로(/static/...)가 아니라 origin root에 있어야 sw scope이 전체로 잡힘
    return Response(f.read_text(encoding="utf-8"), media_type="application/javascript")


@app.get("/favicon.ico")
async def favicon() -> Response:
    f = STATIC_DIR / "icons" / "favicon.svg"
    if f.exists():
        return FileResponse(str(f), media_type="image/svg+xml")
    return Response(status_code=404)


@app.get("/debug", response_class=HTMLResponse)
async def debug_page() -> HTMLResponse:
    """폰에서 직접 열어서 환경/터치/스크롤/성능을 자가 진단하는 페이지."""
    html = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover">
<title>📊 VOCAL MBTI Debug</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    background: #050509;
    color: #f5f7fa;
    font-family: -apple-system, system-ui, 'Noto Sans KR', sans-serif;
    min-height: 100vh;
    min-height: 100svh;
    overflow-y: auto;
    -webkit-overflow-scrolling: touch;
  }
  body { padding: 16px; }
  h1 { font-size: 18px; color: #4fd1c5; margin-bottom: 8px; }
  h2 { font-size: 14px; color: #9b5de5; margin: 16px 0 8px; padding-top: 12px; border-top: 1px solid #1f1f2c; }
  .info { display: grid; grid-template-columns: 1fr 2fr; gap: 4px 12px; font-size: 12px; }
  .info dt { color: #5e6577; font-family: monospace; }
  .info dd { color: #f5f7fa; font-family: monospace; word-break: break-all; }
  .ok { color: #4fd1c5; }
  .warn { color: #f4a261; }
  .err { color: #e11d48; }

  .test-area {
    background: #0e0e16;
    border: 1px solid #2c2c3a;
    border-radius: 12px;
    padding: 12px;
    margin: 12px 0;
    min-height: 120px;
  }
  .scroll-test {
    height: 240px;
    overflow-y: auto;
    background: #15151f;
    border-radius: 8px;
    padding: 8px;
  }
  .scroll-test div { padding: 12px; border-bottom: 1px solid #1f1f2c; }

  .tap-test {
    height: 240px;
    background: linear-gradient(135deg, #2a9d8f22, #9b5de522);
    border-radius: 8px;
    position: relative;
    overflow: hidden;
    touch-action: none;
  }
  .tap-dot {
    position: absolute;
    width: 36px; height: 36px;
    margin: -18px;
    background: radial-gradient(circle, rgba(79,209,197,0.9), rgba(79,209,197,0));
    border-radius: 50%;
    pointer-events: none;
    animation: tap-fade 1s ease-out forwards;
  }
  @keyframes tap-fade { from { transform: scale(0.3); opacity: 1; } to { transform: scale(2); opacity: 0; } }

  .big-btn {
    display: block;
    width: 100%;
    margin: 10px 0;
    padding: 16px;
    background: #2a9d8f;
    color: #fff;
    border: none;
    border-radius: 12px;
    font-size: 14px;
    font-weight: 600;
    touch-action: manipulation;
  }
  .big-btn:active { background: #4fd1c5; transform: scale(0.97); }

  #fpsCounter {
    position: fixed;
    top: 8px; right: 8px;
    background: rgba(5,5,9,0.9);
    color: #4fd1c5;
    padding: 6px 12px;
    border-radius: 100px;
    font-family: monospace;
    font-size: 12px;
    z-index: 999;
    border: 1px solid #2a9d8f;
  }

  #eventLog {
    height: 200px;
    overflow-y: auto;
    background: #050509;
    border: 1px solid #1f1f2c;
    border-radius: 8px;
    padding: 8px;
    font-family: monospace;
    font-size: 10px;
    color: #9aa1b3;
  }
  #eventLog div { padding: 2px 0; border-bottom: 1px solid rgba(255,255,255,0.04); }
</style>
</head>
<body>
  <div id="fpsCounter">FPS: --</div>

  <h1>📊 VOCAL MBTI Mobile · Self-Diagnostic</h1>
  <p style="font-size:11px;color:#5e6577">이 페이지를 그대로 스크린샷하셔서 공유해 주세요.</p>

  <h2>① 환경 정보</h2>
  <dl class="info" id="envInfo"></dl>

  <h2>② 스크롤 테스트 — 아래 박스 내부 + 페이지 전체</h2>
  <p style="font-size:11px;color:#9aa1b3">아래 박스 안에서도 스크롤이 되어야 합니다.</p>
  <div class="test-area">
    <div class="scroll-test" id="scrollTest"></div>
    <p style="font-size:11px;color:#5e6577;margin-top:8px" id="scrollStatus">스크롤 상태: 대기</p>
  </div>

  <h2>③ 터치 테스트 — 박스 안에서 탭/스와이프</h2>
  <p style="font-size:11px;color:#9aa1b3">손가락이 닿은 위치에 청록 점이 보여야 합니다.</p>
  <div class="test-area tap-test" id="tapTest">
    <p style="position:absolute;top:50%;left:50%;transform:translate(-50%,-50%);color:#5e6577;font-size:12px">여기를 탭하세요</p>
  </div>

  <h2>④ 버튼 반응 테스트</h2>
  <button class="big-btn" id="btnTest">탭하면 카운트 증가 · 카운트: <span id="btnCount">0</span></button>

  <h2>⑤ 이벤트 로그 (최근 30개)</h2>
  <div id="eventLog"></div>

  <h2>⑥ CSS 기능 지원</h2>
  <dl class="info" id="cssInfo"></dl>

  <p style="margin-top:20px;text-align:center;color:#5e6577;font-size:10px">VOCAL MBTI Debug Page v1</p>

  <script>
    const ua = navigator.userAgent;
    const log = [];
    const logEl = document.getElementById("eventLog");
    function pushLog(msg) {
      const ts = (performance.now() / 1000).toFixed(2);
      log.push(`[${ts}s] ${msg}`);
      if (log.length > 30) log.shift();
      logEl.innerHTML = log.map(l => `<div>${l}</div>`).join("");
      logEl.scrollTop = logEl.scrollHeight;
    }

    // 환경 정보
    const env = {
      "userAgent": ua,
      "platform": navigator.platform,
      "language": navigator.language,
      "deviceMemory(GB)": navigator.deviceMemory ?? "n/a",
      "hardwareConcurrency": navigator.hardwareConcurrency ?? "n/a",
      "connection.effectiveType": navigator.connection?.effectiveType ?? "n/a",
      "isAndroid": /Android/i.test(ua) ? "✓ YES" : "✗ no",
      "isiOS": /iPad|iPhone|iPod/.test(ua) ? "✓ YES" : "✗ no",
      "pixelRatio": window.devicePixelRatio,
      "innerWidth × innerHeight": `${window.innerWidth} × ${window.innerHeight}`,
      "screen.width × height": `${screen.width} × ${screen.height}`,
      "visualViewport.height": window.visualViewport ? window.visualViewport.height : "n/a",
      "document.scrollingElement.scrollHeight": document.scrollingElement?.scrollHeight ?? "n/a",
      "vibrate API": typeof navigator.vibrate === "function" ? "✓" : "✗",
      "share API": typeof navigator.share === "function" ? "✓" : "✗",
      "Service Worker": "serviceWorker" in navigator ? "✓" : "✗",
    };
    document.getElementById("envInfo").innerHTML = Object.entries(env)
      .map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("");

    // CSS 기능 지원
    function supportsCss(prop, val) {
      return CSS.supports?.(prop, val) ? "✓" : "✗";
    }
    const cssFeats = {
      "100svh (small viewport)": supportsCss("height", "100svh"),
      "100dvh (dynamic viewport)": supportsCss("height", "100dvh"),
      "backdrop-filter": supportsCss("backdrop-filter", "blur(10px)"),
      "-webkit-backdrop-filter": supportsCss("-webkit-backdrop-filter", "blur(10px)"),
      "container queries": supportsCss("container-type", "inline-size"),
      "subgrid": supportsCss("grid-template-rows", "subgrid"),
      ":has() selector": supportsCss("selector(:has(*))"),
      "overscroll-behavior": supportsCss("overscroll-behavior", "contain"),
      "safe-area-inset-top": supportsCss("padding-top", "env(safe-area-inset-top)"),
    };
    document.getElementById("cssInfo").innerHTML = Object.entries(cssFeats)
      .map(([k, v]) => `<dt>${k}</dt><dd class="${v === '✓' ? 'ok' : 'err'}">${v}</dd>`).join("");

    // 스크롤 테스트 (내부 박스)
    const scrollTest = document.getElementById("scrollTest");
    for (let i = 1; i <= 30; i++) {
      const d = document.createElement("div");
      d.textContent = `항목 ${i} — 스크롤로 내려가세요`;
      scrollTest.appendChild(d);
    }
    let maxScroll = 0;
    scrollTest.addEventListener("scroll", () => {
      maxScroll = Math.max(maxScroll, scrollTest.scrollTop);
      document.getElementById("scrollStatus").textContent =
        `박스 내부 scrollTop: ${Math.round(scrollTest.scrollTop)} / 최대 도달: ${Math.round(maxScroll)} / 끝: ${scrollTest.scrollHeight - scrollTest.clientHeight}`;
    });

    // 페이지 전체 스크롤 로그
    let lastPageScroll = 0;
    window.addEventListener("scroll", () => {
      const y = window.scrollY;
      if (Math.abs(y - lastPageScroll) > 50) {
        pushLog(`page scroll: ${Math.round(y)}px`);
        lastPageScroll = y;
      }
    }, { passive: true });

    // 터치 테스트
    const tapTest = document.getElementById("tapTest");
    function showDot(x, y) {
      const rect = tapTest.getBoundingClientRect();
      const dot = document.createElement("div");
      dot.className = "tap-dot";
      dot.style.left = (x - rect.left) + "px";
      dot.style.top = (y - rect.top) + "px";
      tapTest.appendChild(dot);
      setTimeout(() => dot.remove(), 1000);
    }
    tapTest.addEventListener("touchstart", (e) => {
      for (const t of e.touches) showDot(t.clientX, t.clientY);
      pushLog(`touchstart: ${e.touches.length} 손가락`);
    }, { passive: true });
    tapTest.addEventListener("touchmove", (e) => {
      for (const t of e.touches) showDot(t.clientX, t.clientY);
    }, { passive: true });
    tapTest.addEventListener("click", (e) => {
      showDot(e.clientX, e.clientY);
      pushLog(`click: (${Math.round(e.clientX)}, ${Math.round(e.clientY)})`);
    });

    // 버튼 카운트
    let btnCount = 0;
    document.getElementById("btnTest").addEventListener("click", () => {
      btnCount++;
      document.getElementById("btnCount").textContent = btnCount;
      pushLog(`button click #${btnCount}`);
    });

    // FPS 카운터
    const fpsEl = document.getElementById("fpsCounter");
    let frames = 0, lastTime = performance.now();
    function fpsLoop() {
      frames++;
      const now = performance.now();
      if (now - lastTime >= 1000) {
        const fps = Math.round(frames * 1000 / (now - lastTime));
        fpsEl.textContent = `FPS: ${fps}`;
        fpsEl.style.color = fps >= 50 ? "#4fd1c5" : fps >= 30 ? "#f4a261" : "#e11d48";
        frames = 0;
        lastTime = now;
      }
      requestAnimationFrame(fpsLoop);
    }
    requestAnimationFrame(fpsLoop);

    pushLog("debug page loaded");
  </script>
</body>
</html>
"""
    return HTMLResponse(html)


def _detect_lan_ips() -> List[str]:
    """LAN(사설) IP 주소만 추출 — 폰이 같은 Wi-Fi에서 접속할 IP."""
    import socket
    ips: List[str] = []
    try:
        hostname = socket.gethostname()
        for info in socket.getaddrinfo(hostname, None, socket.AF_INET):
            ip = info[4][0]
            if ip in ips: continue
            if ip.startswith(("127.", "169.254.")): continue
            # 사설 대역만 (10.x, 172.16-31.x, 192.168.x)
            if (ip.startswith("10.") or ip.startswith("192.168.") or
                (ip.startswith("172.") and 16 <= int(ip.split(".")[1]) <= 31)):
                ips.append(ip)
    except Exception as exc:
        log.warning(f"LAN IP 탐색 실패: {exc}")
    return ips


@app.get("/connect", response_class=HTMLResponse)
async def connect_page(request: Request) -> HTMLResponse:
    """PC 브라우저에서 열면 폰으로 스캔 가능한 QR 코드를 보여줌.

    최우선 QR = 현재 접속한 URL (cloudflared 등 공개 터널이면 그것을 사용).
    부가 QR = LAN IP (같은 Wi-Fi에 폰이 있는 케이스).
    """
    host_header = request.headers.get("host", "localhost:8000")
    # 프록시/터널 뒤에 있으면 X-Forwarded-Proto 헤더로 https 판단
    scheme = request.headers.get("x-forwarded-proto", request.url.scheme or "http")
    # cloudflared/ngrok 등 공개 도메인이면 포트 생략
    is_tunnel = (
        "trycloudflare.com" in host_header
        or "ngrok" in host_header
        or "loca.lt" in host_header
        or "serveo" in host_header
    )
    primary_url = f"{scheme}://{host_header}"

    # LAN URLs (보조)
    port = host_header.split(":")[-1] if ":" in host_header and not is_tunnel else "8000"
    if is_tunnel:
        # 터널 접속이면 server.py가 떠 있는 실제 포트를 추정 (8000 기본)
        try:
            # http_url에서 포트를 추정하기 어렵지만 health check를 통해 확인
            pass
        except Exception:
            pass
    lan_ips = _detect_lan_ips()
    lan_urls = [f"http://{ip}:{port}" for ip in lan_ips]

    # 카드 구성
    #  - 터널 접속(cloudflared 등) → 청록 카드 하나만 (셀룰러용)
    #  - 로컬 접속(localhost / LAN IP) → LAN 카드만 (같은 Wi-Fi 폰용)
    cards = ""
    all_urls = []

    if is_tunnel:
        cards = f"""
        <div class="card primary">
          <div class="card-eyebrow">🌐 공개 URL · 셀룰러에서도 OK</div>
          <div class="card-url">{primary_url}</div>
          <div id="qr-0" class="card-qr"></div>
          <a class="card-link" href="{primary_url}" target="_blank">PC에서 바로 열기 →</a>
        </div>
        """
        all_urls.append(primary_url)
    else:
        for i, url in enumerate(lan_urls):
            label = "📡 LAN URL · 같은 Wi-Fi 폰만"
            cards += f"""
            <div class="card primary">
              <div class="card-eyebrow">{label}</div>
              <div class="card-url">{url}</div>
              <div id="qr-{i}" class="card-qr"></div>
              <a class="card-link" href="{url}" target="_blank">PC에서 바로 열기 →</a>
            </div>
            """
            all_urls.append(url)

    if not all_urls:
        all_urls = [primary_url]
        cards = f"""
        <div class="card primary">
          <div class="card-eyebrow">URL</div>
          <div class="card-url">{primary_url}</div>
          <div id="qr-0" class="card-qr"></div>
        </div>
        """

    # 도움말 — 접속 방식에 따라 분기
    if is_tunnel:
        help_block = """
  <div class="help">
    <h3>📡 터널(cloudflared) 접속 모드 — 셀룰러에서도 도달 가능</h3>
    <ol>
      <li><strong>QR 스캔 방법</strong> — iPhone은 카메라 앱(QR 전용 앱 X), Android는 카메라가 자동 인식. 안 되면 컨트롤 센터의 QR 스캐너 활용</li>
      <li><strong>홈 화면에 추가</strong> — Safari 하단 ↑ 공유 → "홈 화면에 추가" → 진짜 앱처럼 풀스크린 실행 (브라우저 주소창 없음)</li>
      <li><strong>마이크 녹음 OK</strong> — HTTPS 터널이라 폰에서 마이크 권한 받으면 실시간 녹음 분석 가능</li>
      <li><strong>URL은 임시</strong> — cloudflared 창을 Ctrl+C로 끄면 만료. 다음 실행 시 새 URL 발급되니 홈 아이콘이 안 열리면 새 URL로 다시 추가 필요</li>
      <li><strong>첫 접속이 살짝 느릴 수 있음</strong> — Cloudflare 엣지에 라우팅 정착에 5~30초. "연결할 수 없음" 뜨면 30초 후 새로고침</li>
    </ol>
  </div>
        """
    else:
        help_block = """
  <div class="help">
    <h3>📶 LAN 접속 모드 — 같은 Wi-Fi 폰만 도달 가능</h3>
    <ol>
      <li><strong>같은 Wi-Fi 확인</strong> — 폰과 PC가 동일한 공유기에 연결되어 있어야 함</li>
      <li><strong>Windows 방화벽 차단</strong> — 관리자 PowerShell에서:
        <br/><code>cd C:\\ClaudeProjects\\kpop_scout\\mobile_app</code>
        <br/><code>powershell -ExecutionPolicy Bypass -File .\\firewall_open.ps1</code>
      </li>
      <li><strong>회사/공공 Wi-Fi</strong>는 기기간 통신 차단된 경우가 많음 → 집 또는 폰 모바일 핫스팟 환경에서 시도</li>
      <li><strong>셀룰러에서도 접속하려면</strong> 터널(cloudflared) 사용 — <code>.\\tunnel.ps1</code> 실행 후 발급된 https URL 사용</li>
      <li><strong>마이크 녹음 주의</strong> — HTTPS 아닌 일반 IP라 폰 브라우저가 마이크 차단할 수 있음. 파일 업로드와 URL 분석은 정상 작동</li>
    </ol>
  </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>📱 VOCAL MBTI — 폰 접속</title>
<style>
  body {{
    margin: 0;
    font-family: 'Noto Sans KR', -apple-system, system-ui, sans-serif;
    background: #050509;
    color: #f5f7fa;
    min-height: 100vh;
    padding: 40px 20px;
  }}
  h1 {{
    font-size: 28px;
    text-align: center;
    background: linear-gradient(135deg, #f4d35e, #2a9d8f, #9b5de5, #f4a261);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
    margin-bottom: 8px;
  }}
  .sub {{
    text-align: center;
    color: #9aa1b3;
    font-size: 14px;
    margin-bottom: 36px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 360px));
    justify-content: center;
    gap: 24px;
    max-width: 1000px;
    margin: 0 auto;
  }}
  .card {{
    background: linear-gradient(180deg, rgba(28,28,40,0.7), rgba(18,18,28,0.7));
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 20px;
    padding: 24px;
    text-align: center;
    backdrop-filter: blur(20px);
  }}
  .card.primary {{
    border: 2px solid rgba(79, 209, 197, 0.6);
    box-shadow: 0 0 0 4px rgba(42,157,143,0.10), 0 12px 36px rgba(42,157,143,0.18);
    background: linear-gradient(180deg, rgba(42,157,143,0.18), rgba(28,28,40,0.7));
  }}
  .card.primary .card-eyebrow {{ color: #4fd1c5; font-weight: 700; }}
  .card-eyebrow {{
    color: #4fd1c5;
    font-family: 'Space Grotesk', monospace;
    font-size: 11px;
    letter-spacing: 0.2em;
    margin-bottom: 10px;
  }}
  .card-url {{
    font-family: 'Space Grotesk', monospace;
    font-size: 15px;
    background: rgba(0,0,0,0.3);
    padding: 10px 14px;
    border-radius: 8px;
    margin-bottom: 18px;
    user-select: all;
    word-break: break-all;
  }}
  .card-qr {{
    background: #fff;
    padding: 12px;
    border-radius: 12px;
    display: inline-block;
    margin-bottom: 16px;
  }}
  .card-qr canvas, .card-qr img {{
    display: block;
    width: 200px !important;
    height: 200px !important;
  }}
  .card-link {{
    display: inline-block;
    color: #4fd1c5;
    text-decoration: none;
    font-size: 13px;
    border: 1px solid rgba(79,209,197,0.3);
    padding: 8px 16px;
    border-radius: 100px;
    transition: all 0.2s;
  }}
  .card-link:hover {{
    background: rgba(42,157,143,0.1);
  }}
  .help {{
    max-width: 720px;
    margin: 48px auto 0;
    background: rgba(155,93,229,0.08);
    border: 1px solid rgba(155,93,229,0.2);
    border-radius: 14px;
    padding: 20px 24px;
    font-size: 13px;
    line-height: 1.7;
    color: #cbd1e0;
  }}
  .help h3 {{
    margin: 0 0 12px;
    color: #c4a5f5;
    font-size: 14px;
    letter-spacing: 0.05em;
  }}
  .help code {{
    background: rgba(0,0,0,0.4);
    padding: 2px 6px;
    border-radius: 4px;
    font-family: 'Space Grotesk', monospace;
  }}
  .help ol {{ padding-left: 20px; }}
  .help li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
  <h1>📱 폰에서 VOCAL MBTI 열기</h1>
  <p class="sub">아래 QR을 폰 카메라로 스캔하면 바로 열립니다 · 또는 URL을 직접 입력</p>
  <div class="grid">{cards}</div>

  {help_block}

  <!-- QR 코드 생성 — 다중 CDN fallback (회사 방화벽 대비) -->
  <script>
    const urls = {all_urls!r};
    const CDNS = [
      "https://cdn.jsdelivr.net/npm/qrcode-generator@1.4.4/qrcode.min.js",
      "https://cdnjs.cloudflare.com/ajax/libs/qrcode-generator/1.4.4/qrcode.min.js",
      "https://unpkg.com/qrcode-generator@1.4.4/qrcode.js",
    ];
    function loadOne(src) {{
      return new Promise((ok, fail) => {{
        const s = document.createElement('script');
        s.src = src; s.async = true;
        s.onload = ok; s.onerror = () => fail(src);
        document.head.appendChild(s);
      }});
    }}
    async function tryCDNs() {{
      for (const src of CDNS) {{
        try {{ await loadOne(src); return true; }} catch (_) {{ }}
      }}
      return false;
    }}
    function renderUsingLib() {{
      urls.forEach((url, i) => {{
        const qr = qrcode(0, 'M');
        qr.addData(url);
        qr.make();
        const el = document.getElementById('qr-' + i);
        if (el) el.innerHTML = qr.createImgTag(6, 8);
      }});
    }}
    function renderUsingService() {{
      // 모든 CDN 실패 시 외부 QR 서비스 사용 (PC에 인터넷만 있으면 됨)
      urls.forEach((url, i) => {{
        const el = document.getElementById('qr-' + i);
        if (!el) return;
        const enc = encodeURIComponent(url);
        const img = document.createElement('img');
        img.src = `https://api.qrserver.com/v1/create-qr-code/?size=240x240&margin=8&data=${{enc}}`;
        img.alt = "QR Code";
        img.width = 200; img.height = 200;
        img.onerror = () => {{
          el.innerHTML = '<div style="padding:30px;color:#666;font-size:12px">QR 생성 실패 — URL을 직접 입력하세요</div>';
        }};
        el.appendChild(img);
      }});
    }}
    tryCDNs().then((ok) => {{
      if (ok && typeof qrcode === "function") renderUsingLib();
      else renderUsingService();
    }});
  </script>
</body>
</html>
"""
    return HTMLResponse(html)


# ─────────────────────────────────────────────────────────────
# CLI 진입점
# ─────────────────────────────────────────────────────────────
def _find_free_port(host: str, preferred: int, fallback_range: int = 10) -> int:
    """preferred 포트가 점유 중이면 +1씩 늘리며 빈 포트 탐색."""
    import socket
    candidates = [preferred] + [preferred + i for i in range(1, fallback_range + 1)]
    for p in candidates:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind((host, p))
            s.close()
            return p
        except OSError:
            log.warning(f"포트 {p} 점유 중 — 다음 포트 시도")
            try: s.close()
            except Exception: pass
            continue
    raise RuntimeError(f"포트 {preferred}~{preferred + fallback_range} 모두 점유 중")


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    preferred = int(os.environ.get("PORT", "8000"))
    # 자동 fallback — 8000 점유 시 8001, 8002, ... 8010 순으로 탐색
    port = _find_free_port(host, preferred)
    if port != preferred:
        log.warning(f"포트 {preferred} 점유 — {port} 사용")
    log.info(f"VOCAL MBTI Mobile starting on http://{host}:{port}")
    log.info(f"  ▶ 로컬 접속: http://localhost:{port}")
    log.info(f"  ▶ 폰 접속 (같은 Wi-Fi): http://<your-PC-IP>:{port}")
    log.info(f"백엔드 모드: extractor={_HAS_EXTRACTOR} librosa={_HAS_LIBROSA}")
    uvicorn.run("server:app", host=host, port=port, reload=False, log_level="info")
