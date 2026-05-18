"""
audio_extractor_pro.py — 풍부 통합 오디오 분석 모듈 (v2.3 PoC)
=============================================================

목적:
    엑셀 분석에서 검증된 K-POP 음성 분석용 AI 오픈소스 8종+ 통합.
    각 도구가 측정하는 영역이 달라 종합 시 풍부한 보컬 프로파일 생성.
    PoC 단계라 라이선스 부담 없이 모두 통합.

통합 도구:
    1. librosa (ISC)         — 스펙트럼·다이내믹 (기본)
    2. Parselmouth (GPL 안전) — 포먼트·HNR·Jitter·Shimmer
    3. Resemblyzer (Apache)   — 256-dim 화자 임베딩
    4. CREPE (MIT)            — 정밀 F0 (5센트)
    5. openSMILE (BSD)        — eGeMAPS 88 임상 특징
    6. Essentia (AGPL)        — 음향·리듬·톤 (400+ 특징)
    7. Demucs (MIT)           — 보컬 분리 (선택)
    8. HuBERT (MIT)           — transformers 음색 임베딩
    9. Silero-VAD (MIT)       — 음성 활성 감지
    10. SpeechBrain (Apache)  — 감정 인식 + ECAPA 화자 식별
    11. BasicPitch (Apache)   — 다중 음정 (멜로디 라인)

설계:
    - 각 추출 함수는 graceful fallback (try/except)
    - 한 도구 실패해도 다른 도구 결과로 진행
    - feature dict는 prefix로 도구별 그룹 (예: crepe_*, smile_*)

작성: 2026-05-13
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

from io import BytesIO
from pathlib import Path
from typing import Dict, Optional

import numpy as np


# ============================================================
# 캐시된 모델 (한 번만 로드)
# ============================================================
_CACHE = {}


def _safe_call(fn_name, fn, *args, **kwargs) -> dict:
    """모듈 호출 안전 래퍼 — 실패 시 빈 dict 반환."""
    try:
        result = fn(*args, **kwargs)
        return result if isinstance(result, dict) else {}
    except ImportError as e:
        return {f"_error_{fn_name}": f"ImportError: {e.name}"}
    except Exception as e:
        return {f"_error_{fn_name}": f"{type(e).__name__}: {str(e)[:100]}"}


# ============================================================
# 스마트 트리밍 — 긴 음원도 안전 처리
# ============================================================

def smart_trim_audio(audio_bytes: bytes, target_duration: float = 60.0,
                     max_input_duration: float = 600.0) -> bytes:
    """긴 음원에서 보컬이 가장 풍부한 구간을 자동 선택.

    1시간 음원이든 5분 음원이든 → 가장 보컬 풍부한 60초 추출.
    사용자는 음원 길이 신경쓸 필요 없음. 시스템이 자동 처리.

    동작:
        1. 음원을 최대 10분으로 제한 로드 (메모리 안전)
        2. 1초 단위 RMS energy 계산 (보컬 강도)
        3. 60초 슬라이딩 윈도우로 가장 강한 구간 찾기
        4. 그 구간만 추출하여 WAV bytes로 반환

    Args:
        audio_bytes: 원본 오디오 바이트
        target_duration: 추출할 구간 길이 (초). 기본 60초.
        max_input_duration: 처리할 최대 입력 길이 (초). 기본 10분.

    Returns:
        잘린 오디오의 WAV bytes (target_duration 길이)
        오류 시 원본 audio_bytes 반환 (graceful)
    """
    try:
        import librosa
        import soundfile as sf

        # 1. 음원 로드 (최대 10분으로 제한 — 1시간 음원도 안전)
        y, sr = librosa.load(
            BytesIO(audio_bytes),
            sr=22050, mono=True,
            duration=max_input_duration,
        )

        target_samples = int(target_duration * sr)

        # 이미 충분히 짧으면 그대로 반환 (단 WAV 형식으로 통일)
        if len(y) <= target_samples * 1.1:
            buf = BytesIO()
            sf.write(buf, y, sr, format='WAV')
            return buf.getvalue()

        # 2. RMS energy 계산 (보컬 강도 = 1초 단위)
        frame_length = int(sr * 1.0)
        hop_length = int(sr * 0.5)
        rms = librosa.feature.rms(
            y=y, frame_length=frame_length, hop_length=hop_length
        )[0]

        # 3. target_duration 윈도우 슬라이딩으로 평균 RMS 가장 높은 구간
        window_frames = int(target_duration / 0.5)
        if len(rms) < window_frames:
            window_frames = len(rms)

        # cumulative sum으로 효율 계산
        if len(rms) > window_frames:
            cumsum = np.cumsum(rms)
            window_sums = cumsum[window_frames:] - cumsum[:-window_frames]
            best_start = int(np.argmax(window_sums))
        else:
            best_start = 0

        # 4. 샘플 단위로 변환
        start_sample = best_start * hop_length
        end_sample = min(start_sample + target_samples, len(y))
        trimmed = y[start_sample:end_sample]

        # WAV로 인코딩
        buf = BytesIO()
        sf.write(buf, trimmed, sr, format='WAV')
        print(f"[SMART_TRIM] 원본 {len(y)/sr:.1f}s → {len(trimmed)/sr:.1f}s "
              f"(보컬 풍부 구간 {start_sample/sr:.1f}s~{end_sample/sr:.1f}s)")
        return buf.getvalue()

    except Exception as e:
        print(f"[SMART_TRIM 실패] {type(e).__name__}: {e} — 원본 사용")
        return audio_bytes


# ============================================================
# 1. librosa — 기본 스펙트럼/다이내믹
# ============================================================

def _extract_librosa(audio_bytes: bytes, sr: int = 22050) -> dict:
    import librosa
    y, sr_loaded = librosa.load(BytesIO(audio_bytes), sr=sr, mono=True, duration=90.0)
    y, _ = librosa.effects.trim(y, top_db=25)
    if len(y) < sr_loaded:
        raise ValueError("음원이 너무 짧습니다")

    # HPSS 분리
    y_harm, y_perc = librosa.effects.hpss(y, margin=3.0)

    feats = {}
    feats["librosa_spectral_centroid_mean_hz"] = float(np.mean(librosa.feature.spectral_centroid(y=y_harm, sr=sr_loaded)[0]))
    feats["librosa_spectral_centroid_std_hz"] = float(np.std(librosa.feature.spectral_centroid(y=y_harm, sr=sr_loaded)[0]))
    feats["librosa_spectral_rolloff_85_hz"] = float(np.mean(librosa.feature.spectral_rolloff(y=y_harm, sr=sr_loaded, roll_percent=0.85)[0]))
    feats["librosa_spectral_bandwidth_mean"] = float(np.mean(librosa.feature.spectral_bandwidth(y=y_harm, sr=sr_loaded)[0]))
    feats["librosa_spectral_contrast_mean"] = float(np.mean(librosa.feature.spectral_contrast(y=y_harm, sr=sr_loaded)))
    feats["librosa_spectral_flatness_mean"] = float(np.mean(librosa.feature.spectral_flatness(y=y_harm)[0]))
    feats["librosa_zcr_mean"] = float(np.mean(librosa.feature.zero_crossing_rate(y=y_harm)[0]))

    # MFCC 13개
    mfcc = librosa.feature.mfcc(y=y_harm, sr=sr_loaded, n_mfcc=13)
    for i in range(13):
        feats[f"librosa_mfcc_{i+1}_mean"] = float(np.mean(mfcc[i]))
        feats[f"librosa_mfcc_{i+1}_std"] = float(np.std(mfcc[i]))

    # RMS/다이내믹
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    rms_db = 20 * np.log10(rms + 1e-8)
    feats["librosa_rms_mean_db"] = float(np.mean(rms_db))
    feats["librosa_rms_std_db"] = float(np.std(rms_db))
    feats["librosa_dynamic_range_db"] = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))

    # Onset
    onset = librosa.onset.onset_strength(y=y, sr=sr_loaded)
    feats["librosa_onset_mean"] = float(np.mean(onset))
    feats["librosa_onset_std"] = float(np.std(onset))

    # Tempo & beat
    try:
        tempo, beats = librosa.beat.beat_track(y=y_perc, sr=sr_loaded)
        feats["librosa_tempo_bpm"] = float(tempo) if not np.isnan(tempo) else 0.0
        feats["librosa_beat_count"] = int(len(beats))
    except Exception:
        feats["librosa_tempo_bpm"] = 0.0
        feats["librosa_beat_count"] = 0

    # Tonal features
    try:
        chroma = librosa.feature.chroma_stft(y=y_harm, sr=sr_loaded)
        feats["librosa_chroma_mean"] = float(np.mean(chroma))
        feats["librosa_chroma_std"] = float(np.std(chroma))
        tonnetz = librosa.feature.tonnetz(y=y_harm, sr=sr_loaded)
        feats["librosa_tonnetz_mean"] = float(np.mean(tonnetz))
    except Exception:
        pass

    return feats


# ============================================================
# 2. Parselmouth — 정밀 음성 분석 (포먼트·HNR·Jitter·Shimmer)
# ============================================================

def _extract_parselmouth(audio_bytes: bytes) -> dict:
    import parselmouth
    from parselmouth.praat import call
    import soundfile as sf

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    sound = parselmouth.Sound(data.astype(np.float64), sampling_frequency=sr)

    feats = {}

    # 포먼트 F1~F4 정밀 측정
    try:
        formants = sound.to_formant_burg(max_number_of_formants=5, maximum_formant=5500)
        time_points = np.linspace(0.1, sound.duration - 0.1, 30)
        for f_num in [1, 2, 3, 4]:
            vals = []
            for t in time_points:
                v = call(formants, "Get value at time", f_num, t, "Hertz", "Linear")
                if not np.isnan(v):
                    vals.append(v)
            if vals:
                feats[f"praat_formant_{f_num}_mean_hz"] = float(np.median(vals))
                feats[f"praat_formant_{f_num}_std_hz"] = float(np.std(vals))
    except Exception:
        pass

    # HNR
    try:
        harmonicity = sound.to_harmonicity_cc()
        hnr = call(harmonicity, "Get mean", 0, 0)
        if not np.isnan(hnr):
            feats["praat_hnr_db"] = float(np.clip(hnr, 0, 40))
    except Exception:
        pass

    # Jitter / Shimmer
    try:
        pp = call(sound, "To PointProcess (periodic, cc)", 75, 600)
        feats["praat_jitter_local"] = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
        feats["praat_jitter_rap"] = float(call(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3))
        feats["praat_shimmer_local"] = float(call([sound, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
        feats["praat_shimmer_apq11"] = float(call([sound, pp], "Get shimmer (apq11)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    except Exception:
        pass

    # F0 (Pitch)
    try:
        pitch = sound.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=600)
        f0_values = pitch.selected_array['frequency']
        f0_values = f0_values[f0_values > 0]
        if len(f0_values) > 0:
            feats["praat_f0_mean_hz"] = float(np.mean(f0_values))
            feats["praat_f0_std_hz"] = float(np.std(f0_values))
            feats["praat_f0_min_hz"] = float(np.min(f0_values))
            feats["praat_f0_max_hz"] = float(np.max(f0_values))
            feats["praat_f0_range_semitones"] = float(12 * np.log2(np.max(f0_values) / np.min(f0_values)))
    except Exception:
        pass

    return feats


# ============================================================
# 3. torchcrepe — PyTorch 기반 정밀 F0 (TF 불필요, 가벼움)
# ============================================================

def _extract_crepe(audio_bytes: bytes) -> dict:
    import torchcrepe
    import torch
    import soundfile as sf

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)
        sr = 16000

    audio_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(0)

    # torchcrepe F0 + periodicity (신뢰도)
    pitch, periodicity = torchcrepe.predict(
        audio_tensor, sr,
        hop_length=160,  # 10ms hop
        fmin=50, fmax=600,
        model='tiny',  # tiny / full
        decoder=torchcrepe.decode.viterbi,
        return_periodicity=True,
        batch_size=512,
        device='cpu',
    )

    pitch_np = pitch.squeeze().numpy()
    periodicity_np = periodicity.squeeze().numpy()

    mask = periodicity_np > 0.5
    f0_clean = pitch_np[mask]
    feats = {}
    if len(f0_clean) > 0:
        feats["crepe_f0_mean_hz"] = float(np.mean(f0_clean))
        feats["crepe_f0_median_hz"] = float(np.median(f0_clean))
        feats["crepe_f0_std_hz"] = float(np.std(f0_clean))
        feats["crepe_f0_min_hz"] = float(np.min(f0_clean))
        feats["crepe_f0_max_hz"] = float(np.max(f0_clean))
        feats["crepe_f0_range_st"] = float(12 * np.log2(np.max(f0_clean) / max(np.min(f0_clean), 1)))
        feats["crepe_confidence_mean"] = float(np.mean(periodicity_np))
        feats["crepe_voiced_ratio"] = float(np.sum(mask) / len(periodicity_np))

        # 비브라토 분석
        f0_diff = np.abs(np.diff(f0_clean))
        feats["crepe_vibrato_extent_hz"] = float(np.std(f0_diff))
    return feats


# ============================================================
# 4. openSMILE — eGeMAPS 88 임상 표준 특징
# ============================================================

def _extract_opensmile(audio_bytes: bytes) -> dict:
    import opensmile
    import soundfile as sf

    if "opensmile_egemaps" not in _CACHE:
        _CACHE["opensmile_egemaps"] = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    smile = _CACHE["opensmile_egemaps"]

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)

    df = smile.process_signal(data.astype(np.float64), sr)
    row = df.iloc[0].to_dict()
    # 키 이름 단순화
    return {f"smile_{k}": float(v) for k, v in row.items() if isinstance(v, (int, float, np.floating))}


# ============================================================
# 5. Essentia — 풍부 음향/리듬/톤 분석
# ============================================================

def _extract_essentia(audio_bytes: bytes) -> dict:
    import essentia.standard as es
    import tempfile

    # Essentia는 파일에서 로드해야 함
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        import soundfile as sf
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        audio_path = tmp.name

    try:
        loader = es.MonoLoader(filename=audio_path, sampleRate=44100)
        audio = loader()

        feats = {}

        # MusicExtractor — 종합 분석
        try:
            extractor = es.MusicExtractor(
                lowlevelStats=['mean', 'stdev'],
                rhythmStats=['mean'],
                tonalStats=['mean'],
            )
            pool = extractor(audio_path)[0]

            # 핵심 특징만 추출
            keys_of_interest = [
                'lowlevel.average_loudness',
                'lowlevel.dynamic_complexity',
                'lowlevel.spectral_complexity.mean',
                'lowlevel.spectral_energy.mean',
                'lowlevel.spectral_entropy.mean',
                'rhythm.bpm',
                'rhythm.beats_count',
                'rhythm.danceability',
                'tonal.key_strength',
                'tonal.tuning_frequency',
            ]
            for k in keys_of_interest:
                try:
                    v = pool[k]
                    if isinstance(v, (int, float, np.floating)):
                        feats[f"essentia_{k.replace('.', '_')}"] = float(v)
                except Exception:
                    pass
        except Exception:
            # MusicExtractor 실패 시 개별 알고리즘 사용
            try:
                rhythm = es.RhythmExtractor2013(method="multifeature")
                bpm, _, _, _, _ = rhythm(audio)
                feats["essentia_rhythm_bpm"] = float(bpm)
            except Exception:
                pass

            try:
                loudness = es.LoudnessEBUR128()
                _, _, integrated, _ = loudness(es.StereoMuxer()(audio, audio))
                feats["essentia_loudness_lufs"] = float(integrated)
            except Exception:
                pass

        return feats
    finally:
        Path(audio_path).unlink(missing_ok=True)


# ============================================================
# 6. Demucs — 보컬 분리 (전처리용)
# ============================================================

def separate_vocal_demucs(audio_bytes: bytes) -> Optional[np.ndarray]:
    """Demucs로 보컬 트랙 분리. CPU 추론으로 30초~1분 소요. 실패 시 None.

    두 가지 API 자동 시도:
    1) demucs.api.Separator (4.x 신규 API) — 일부 빌드에서 누락 가능
    2) demucs.pretrained + demucs.apply (3.x/4.x 호환 저레벨 API) — 안정적
    """
    import soundfile as sf
    import torch

    # 오디오 로드
    try:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim == 1:
            data = np.stack([data, data])
    except Exception as e:
        print(f"[DEMUCS AUDIO LOAD FAILED] {type(e).__name__}: {str(e)}")
        return None

    # API 1: demucs.api.Separator (신규)
    try:
        import demucs.api
        if "demucs" not in _CACHE:
            _CACHE["demucs"] = demucs.api.Separator(
                model="htdemucs", device="cpu", segment=10,
            )
        separator = _CACHE["demucs"]
        tensor = torch.from_numpy(data.T.astype(np.float32))
        _, sources = separator.separate_tensor(tensor, sr)
        if "vocals" in sources:
            vocals = sources["vocals"].cpu().numpy().T.mean(axis=1)
            print("[DEMUCS] Success via demucs.api (new API)")
            return vocals.astype(np.float32)
    except ModuleNotFoundError as e:
        print(f"[DEMUCS] api module missing, trying low-level API: {str(e)}")
    except Exception as e:
        print(f"[DEMUCS api FAILED] {type(e).__name__}: {str(e)}")

    # API 2: demucs.pretrained + demucs.apply (저레벨, 호환성 높음)
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model

        if "demucs_model" not in _CACHE:
            _CACHE["demucs_model"] = get_model("htdemucs")
        model = _CACHE["demucs_model"]
        model.cpu().eval()

        # 입력 형식: (batch, channels, samples) — float32 텐서
        # demucs는 44.1kHz 모델 — sr이 다르면 리샘플링 필요
        if sr != 44100:
            import librosa
            data_resampled = librosa.resample(
                data.mean(axis=0) if data.ndim > 1 else data,
                orig_sr=sr, target_sr=44100,
            )
            data = np.stack([data_resampled, data_resampled])
            sr = 44100

        # (channels, samples) → (1, channels, samples)
        tensor = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)

        with torch.no_grad():
            # segment 파라미터 제거 — 모델 기본 segmentation 사용 (안전)
            # split=True가 demucs의 기본 동작이며 내부적으로 적절히 처리
            sources = apply_model(model, tensor, device="cpu")
        # sources shape: (batch, n_sources, channels, samples)
        # model.sources: ['drums', 'bass', 'other', 'vocals']
        source_names = list(model.sources)
        if "vocals" in source_names:
            idx = source_names.index("vocals")
            vocals_stereo = sources[0, idx].cpu().numpy()  # (channels, samples)
            vocals = vocals_stereo.mean(axis=0)  # mono 변환
            print(f"[DEMUCS] Success via low-level API. Sources: {source_names}, "
                  f"vocals_shape: {vocals.shape}, sr: {sr}")
            return vocals.astype(np.float32)
        else:
            print(f"[DEMUCS] vocals not in source_names: {source_names}")
    except Exception as e:
        import traceback
        print(f"[DEMUCS low-level FAILED] {type(e).__name__}: {str(e)}")
        print(traceback.format_exc()[:1500])

    return None


# ============================================================
# 7. HuBERT — transformers 음색 임베딩
# ============================================================

def _extract_hubert(audio_bytes: bytes) -> dict:
    from transformers import HubertModel, Wav2Vec2FeatureExtractor
    import torch
    import soundfile as sf

    if "hubert" not in _CACHE:
        model_name = "facebook/hubert-base-ls960"
        _CACHE["hubert_extractor"] = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        _CACHE["hubert"] = HubertModel.from_pretrained(model_name).eval()
    fe = _CACHE["hubert_extractor"]
    model = _CACHE["hubert"]

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

    inputs = fe(data, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    # 마지막 hidden state 평균 → 768-dim 임베딩
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()

    feats = {}
    feats["hubert_embedding"] = embedding.tolist()  # 768-dim
    feats["hubert_embedding_norm"] = float(np.linalg.norm(embedding))
    feats["hubert_embedding_mean"] = float(np.mean(embedding))
    feats["hubert_embedding_std"] = float(np.std(embedding))
    return feats


# ============================================================
# 8. Silero-VAD — 음성 활성 감지
# ============================================================

def _extract_silero_vad(audio_bytes: bytes) -> dict:
    import torch
    import soundfile as sf

    if "silero_vad" not in _CACHE:
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True,
            onnx=False,
        )
        _CACHE["silero_vad"] = (model, utils)
    model, utils = _CACHE["silero_vad"]
    (get_speech_timestamps, _, read_audio, _, _) = utils

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

    tensor = torch.from_numpy(data.astype(np.float32))
    timestamps = get_speech_timestamps(tensor, model, sampling_rate=16000)

    feats = {}
    feats["silero_speech_segments"] = len(timestamps)
    if timestamps:
        total_speech = sum(t['end'] - t['start'] for t in timestamps) / 16000  # 초
        total_audio = len(data) / 16000
        feats["silero_speech_ratio"] = float(total_speech / total_audio)
        feats["silero_speech_duration_sec"] = float(total_speech)
    else:
        feats["silero_speech_ratio"] = 0.0
        feats["silero_speech_duration_sec"] = 0.0
    return feats


# ============================================================
# 9. SpeechBrain — 감정 인식 + ECAPA 화자 임베딩
# ============================================================

def _extract_speechbrain_emotion(audio_bytes: bytes) -> dict:
    from speechbrain.inference.interfaces import foreign_class
    import soundfile as sf
    import torch

    if "sb_emotion" not in _CACHE:
        _CACHE["sb_emotion"] = foreign_class(
            source="speechbrain/emotion-recognition-wav2vec2-IEMOCAP",
            pymodule_file="custom_interface.py",
            classname="CustomEncoderWav2vec2Classifier",
            savedir="~/.cache/sb_emotion",
        )
    classifier = _CACHE["sb_emotion"]

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

    # 최대 10초만 (메모리 절약)
    if len(data) > 16000 * 10:
        data = data[: 16000 * 10]

    tensor = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)
    out_prob, score, index, text_lab = classifier.classify_batch(tensor)

    feats = {}
    feats["sb_emotion_label"] = str(text_lab[0]) if text_lab else "unknown"
    feats["sb_emotion_score"] = float(score[0]) if hasattr(score, '__len__') else float(score)

    # 4가지 감정 확률 (neutral, happy, sad, angry)
    probs = out_prob[0].detach().cpu().numpy() if hasattr(out_prob, 'detach') else out_prob[0]
    emotion_names = ["neutral", "angry", "happy", "sad"]
    for i, name in enumerate(emotion_names[:len(probs)]):
        feats[f"sb_emotion_{name}_prob"] = float(probs[i])
    return feats


def _extract_speechbrain_ecapa(audio_bytes: bytes) -> dict:
    """ECAPA-TDNN 화자 임베딩 — 192-dim."""
    from speechbrain.inference.speaker import EncoderClassifier
    import soundfile as sf
    import torch

    if "sb_ecapa" not in _CACHE:
        _CACHE["sb_ecapa"] = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir="~/.cache/sb_ecapa",
        )
    classifier = _CACHE["sb_ecapa"]

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

    tensor = torch.from_numpy(data.astype(np.float32)).unsqueeze(0)
    embedding = classifier.encode_batch(tensor)
    emb = embedding.squeeze().detach().cpu().numpy()

    feats = {}
    feats["ecapa_embedding"] = emb.tolist()  # 192-dim
    feats["ecapa_embedding_norm"] = float(np.linalg.norm(emb))
    feats["ecapa_embedding_mean"] = float(np.mean(emb))
    feats["ecapa_embedding_std"] = float(np.std(emb))
    return feats


# ============================================================
# 10. BasicPitch — 다중 음정 검출 (Spotify)
# ============================================================

def _extract_basicpitch(audio_bytes: bytes) -> dict:
    from basic_pitch.inference import predict
    import tempfile
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        path = tmp.name

    try:
        model_output, midi_data, note_events = predict(path)
        feats = {}
        if note_events:
            durations = [end - start for start, end, _, _, _ in note_events]
            pitches = [pitch for _, _, pitch, _, _ in note_events]
            velocities = [vel for _, _, _, vel, _ in note_events]
            feats["bp_note_count"] = len(note_events)
            feats["bp_pitch_min"] = int(min(pitches))
            feats["bp_pitch_max"] = int(max(pitches))
            feats["bp_pitch_range"] = int(max(pitches) - min(pitches))
            feats["bp_pitch_mean"] = float(np.mean(pitches))
            feats["bp_duration_mean"] = float(np.mean(durations))
            feats["bp_velocity_mean"] = float(np.mean(velocities))
        else:
            feats["bp_note_count"] = 0
        return feats
    finally:
        Path(path).unlink(missing_ok=True)


# ============================================================
# 11. Wav2Vec 2.0 — 음성 임베딩 (transformers)
# ============================================================

def _extract_wav2vec(audio_bytes: bytes) -> dict:
    from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
    import torch
    import soundfile as sf

    if "wav2vec" not in _CACHE:
        model_name = "facebook/wav2vec2-base"
        _CACHE["wav2vec_fe"] = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        _CACHE["wav2vec"] = Wav2Vec2Model.from_pretrained(model_name).eval()
    fe = _CACHE["wav2vec_fe"]
    model = _CACHE["wav2vec"]

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

    inputs = fe(data, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return {
        "wav2vec_embedding": embedding.tolist(),
        "wav2vec_embedding_norm": float(np.linalg.norm(embedding)),
        "wav2vec_embedding_mean": float(np.mean(embedding)),
        "wav2vec_embedding_std": float(np.std(embedding)),
    }


# ============================================================
# 12. WavLM — 화자 식별 강함 (Microsoft, transformers)
# ============================================================

def _extract_wavlm(audio_bytes: bytes) -> dict:
    from transformers import WavLMModel, Wav2Vec2FeatureExtractor
    import torch
    import soundfile as sf

    if "wavlm" not in _CACHE:
        model_name = "microsoft/wavlm-base"
        _CACHE["wavlm_fe"] = Wav2Vec2FeatureExtractor.from_pretrained(model_name)
        _CACHE["wavlm"] = WavLMModel.from_pretrained(model_name).eval()
    fe = _CACHE["wavlm_fe"]
    model = _CACHE["wavlm"]

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import librosa
        data = librosa.resample(data.astype(np.float32), orig_sr=sr, target_sr=16000)

    inputs = fe(data, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs)
    embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return {
        "wavlm_embedding": embedding.tolist(),
        "wavlm_embedding_norm": float(np.linalg.norm(embedding)),
    }


# ============================================================
# 13. Whisper — 한국어 가사 추출 (자체 운영)
# ============================================================

def _extract_whisper(audio_bytes: bytes) -> dict:
    import whisper
    import tempfile
    import soundfile as sf

    if "whisper" not in _CACHE:
        # tiny 모델 (~75MB) — 빠른 추론
        _CACHE["whisper"] = whisper.load_model("tiny")
    model = _CACHE["whisper"]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        path = tmp.name

    try:
        result = model.transcribe(path, language="ko", fp16=False)
        text = result.get("text", "").strip()
        return {
            "whisper_lyrics_text": text[:500],  # 최대 500자
            "whisper_lyrics_length": len(text),
            "whisper_word_count": len(text.split()),
            "whisper_detected_language": result.get("language", "unknown"),
        }
    finally:
        Path(path).unlink(missing_ok=True)


# ============================================================
# 14. pyannote.audio — 화자 변화 감지·임베딩
# ============================================================

def _extract_pyannote(audio_bytes: bytes) -> dict:
    # pyannote는 HuggingFace 토큰 필요 — 무료 모델만 사용
    from pyannote.audio import Inference
    import tempfile
    import soundfile as sf

    if "pyannote_emb" not in _CACHE:
        _CACHE["pyannote_emb"] = Inference(
            "pyannote/embedding",
            window="whole",
            device="cpu",
        )
    inference = _CACHE["pyannote_emb"]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        path = tmp.name

    try:
        embedding = inference(path)
        emb_array = np.asarray(embedding).flatten()
        return {
            "pyannote_embedding": emb_array.tolist(),
            "pyannote_embedding_dim": len(emb_array),
            "pyannote_embedding_norm": float(np.linalg.norm(emb_array)),
        }
    finally:
        Path(path).unlink(missing_ok=True)


# ============================================================
# 15. aubio — 비트·온셋·박자 (GPL, PoC 단계만)
# ============================================================

def _extract_aubio(audio_bytes: bytes) -> dict:
    import aubio
    import soundfile as sf

    data, sr = sf.read(BytesIO(audio_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    data = data.astype(np.float32)

    feats = {}

    # Tempo (BPM)
    win_s = 1024
    hop_s = 512
    tempo = aubio.tempo("default", win_s, hop_s, sr)
    beats = []
    for i in range(0, len(data) - hop_s, hop_s):
        chunk = data[i : i + hop_s]
        if tempo(chunk):
            beats.append(tempo.get_last_s())
    feats["aubio_bpm"] = float(tempo.get_bpm()) if hasattr(tempo, 'get_bpm') else 0.0
    feats["aubio_beat_count"] = len(beats)

    # Onset (음 시작 시점)
    onset = aubio.onset("default", win_s, hop_s, sr)
    onset_count = 0
    for i in range(0, len(data) - hop_s, hop_s):
        chunk = data[i : i + hop_s]
        if onset(chunk):
            onset_count += 1
    feats["aubio_onset_count"] = onset_count

    return feats


# ============================================================
# 16. Madmom — 음정·리듬 학술 모델
# ============================================================

def _extract_madmom(audio_bytes: bytes) -> dict:
    from madmom.features.beats import BeatTrackingProcessor, RNNBeatProcessor
    from madmom.features.onsets import RNNOnsetProcessor
    import tempfile
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        path = tmp.name

    feats = {}
    try:
        # Beat tracking (RNN 기반)
        beat_proc = RNNBeatProcessor()
        beat_tracker = BeatTrackingProcessor(fps=100)
        beat_activations = beat_proc(path)
        beats = beat_tracker(beat_activations)
        feats["madmom_beat_count"] = len(beats)
        if len(beats) > 1:
            bpm = 60.0 / np.mean(np.diff(beats))
            feats["madmom_bpm"] = float(bpm)

        # Onset (RNN 기반)
        onset_proc = RNNOnsetProcessor()
        onset_activations = onset_proc(path)
        feats["madmom_onset_strength_mean"] = float(np.mean(onset_activations))
        feats["madmom_onset_strength_max"] = float(np.max(onset_activations))
    except Exception:
        pass
    finally:
        Path(path).unlink(missing_ok=True)

    return feats


# ============================================================
# 17. Music21 — 음악 이론 분석
# ============================================================

def _extract_music21(audio_bytes: bytes) -> dict:
    """음악 이론 분석 — librosa.pyin으로 F0 추출 → pretty_midi MIDI 생성 → music21 분석.

    이전에는 basic_pitch에 의존했으나 의존성 충돌로 librosa.pyin + pretty_midi 조합으로 전환.
    Key(조성), 음역대, 음정 분포 등 음악 이론 차원의 측정값 산출.
    """
    import librosa
    import pretty_midi
    from music21 import converter
    import tempfile

    # 1) librosa로 오디오 → F0 contour
    data, sr = librosa.load(BytesIO(audio_bytes), sr=22050, mono=True)
    f0, _, _ = librosa.pyin(
        data,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=2048,
    )

    # 2) F0 → MIDI 노트 세그먼트
    hop_length = 512
    frame_duration = hop_length / sr
    notes_list = []  # (start_sec, end_sec, midi_pitch)
    cur_pitch = None
    cur_start = 0.0
    for i, f in enumerate(f0):
        t = i * frame_duration
        if f is None or np.isnan(f) or f <= 0:
            if cur_pitch is not None:
                notes_list.append((cur_start, t, cur_pitch))
                cur_pitch = None
            continue
        p = pretty_midi.hz_to_note_number(f)
        if cur_pitch is None:
            cur_pitch = round(p)
            cur_start = t
        elif abs(p - cur_pitch) >= 1.0:
            notes_list.append((cur_start, t, cur_pitch))
            cur_pitch = round(p)
            cur_start = t
    if cur_pitch is not None:
        notes_list.append((cur_start, len(f0) * frame_duration, cur_pitch))

    # 너무 짧은 노트(50ms 미만) 제외
    notes_list = [n for n in notes_list if (n[1] - n[0]) >= 0.05]

    feats = {}
    if not notes_list:
        return feats

    # 3) pretty_midi 객체 생성 → 임시 MIDI 파일로 저장 → music21이 파싱
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0)
    for start, end, pitch in notes_list:
        pitch_int = int(np.clip(pitch, 0, 127))
        inst.notes.append(pretty_midi.Note(velocity=80, pitch=pitch_int, start=start, end=end))
    pm.instruments.append(inst)

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp_mid:
        midi_path = tmp_mid.name

    try:
        pm.write(midi_path)

        # 4) music21 분석
        score = converter.parse(midi_path)

        # Key estimation (조성 분석)
        try:
            key = score.analyze("key")
            feats["music21_key"] = str(key)
            feats["music21_key_tonic"] = str(key.tonic)
            feats["music21_key_mode"] = str(key.mode)
            feats["music21_key_correlation"] = float(key.correlationCoefficient)
        except Exception:
            pass

        # Pitch range (음역대)
        try:
            pitches = [n.pitch.midi for n in score.flatten().notes if hasattr(n, 'pitch')]
            if pitches:
                feats["music21_pitch_min"] = int(min(pitches))
                feats["music21_pitch_max"] = int(max(pitches))
                feats["music21_pitch_range"] = int(max(pitches) - min(pitches))
                feats["music21_pitch_mean"] = float(np.mean(pitches))
                feats["music21_pitch_std"] = float(np.std(pitches))
                feats["music21_note_count"] = len(pitches)
        except Exception:
            pass

        return feats
    finally:
        Path(midi_path).unlink(missing_ok=True)


# ============================================================
# 18. pretty_midi — MIDI 정밀 분석
# ============================================================

def _extract_pretty_midi(audio_bytes: bytes) -> dict:
    """librosa.pyin으로 F0 추출 → 노트 세그먼트화 → pretty_midi 스타일 통계 산출.

    이전에는 basic_pitch.inference.predict를 사용했으나 의존성 충돌로 제외됨.
    librosa는 이미 안전 셋에 포함되어 있어 안정적.
    """
    import librosa
    import pretty_midi

    # 오디오 로드 (librosa 표준 22050Hz)
    data, sr = librosa.load(BytesIO(audio_bytes), sr=22050, mono=True)

    feats = {}
    feats["pmidi_duration"] = float(len(data) / sr)

    # pyin: 확률적 YIN F0 검출 (librosa 내장, 별도 의존성 없음)
    # fmin=C2(65Hz), fmax=C7(2093Hz) — 보컬 일반 범위
    f0, voiced_flag, _ = librosa.pyin(
        data,
        fmin=librosa.note_to_hz("C2"),
        fmax=librosa.note_to_hz("C7"),
        sr=sr,
        frame_length=2048,
    )

    # 템포 (librosa beat tracking)
    try:
        tempo, _ = librosa.beat.beat_track(y=data, sr=sr)
        feats["pmidi_estimated_tempo"] = float(np.atleast_1d(tempo)[0])
    except Exception:
        feats["pmidi_estimated_tempo"] = 0.0

    # F0 → MIDI 노트 변환 (Hz → MIDI 번호: 69 + 12*log2(f/440))
    midi_pitches = []
    for f in f0:
        if f is not None and not np.isnan(f) and f > 0:
            midi_pitches.append(pretty_midi.hz_to_note_number(f))

    if not midi_pitches:
        feats["pmidi_note_count"] = 0
        return feats

    midi_pitches = np.array(midi_pitches)

    # 노트 세그먼트화 (연속 프레임에서 피치 차이 0.5 미만이면 같은 노트)
    hop_length = 512  # librosa.pyin 기본 hop
    frame_duration_sec = hop_length / sr
    notes = []  # [(midi_pitch, duration_sec), ...]
    cur_pitch = midi_pitches[0]
    cur_frames = 1
    for p in midi_pitches[1:]:
        if abs(p - cur_pitch) < 0.5:
            cur_frames += 1
        else:
            notes.append((cur_pitch, cur_frames * frame_duration_sec))
            cur_pitch = p
            cur_frames = 1
    notes.append((cur_pitch, cur_frames * frame_duration_sec))

    # 너무 짧은 노트(50ms 미만) 제외 — 노이즈 필터
    notes = [n for n in notes if n[1] >= 0.05]

    if notes:
        pitches = [n[0] for n in notes]
        durations = [n[1] for n in notes]
        feats["pmidi_note_count"] = len(notes)
        feats["pmidi_pitch_mean"] = float(np.mean(pitches))
        feats["pmidi_pitch_std"] = float(np.std(pitches))
        feats["pmidi_pitch_min"] = float(np.min(pitches))
        feats["pmidi_pitch_max"] = float(np.max(pitches))
        feats["pmidi_pitch_range"] = float(np.max(pitches) - np.min(pitches))
        feats["pmidi_duration_mean"] = float(np.mean(durations))
        feats["pmidi_duration_std"] = float(np.std(durations))
        # velocity는 F0 기반 추출에서는 산출 불가 → RMS로 근사
        rms = librosa.feature.rms(y=data)[0]
        feats["pmidi_velocity_mean"] = float(np.mean(rms) * 127)  # 0~127 스케일

    return feats


# ============================================================
# 19. Spleeter — 빠른 보컬 분리 (Demucs 백업)
# ============================================================

def _extract_spleeter(audio_bytes: bytes) -> dict:
    # Spleeter는 매우 무거움 — 별도 함수로 보컬 트랙만 추출
    # 여기서는 측정 결과만 반환 (보컬 분리 성공/실패 + 품질)
    from spleeter.separator import Separator
    import tempfile
    import soundfile as sf

    if "spleeter" not in _CACHE:
        _CACHE["spleeter"] = Separator("spleeter:2stems")
    separator = _CACHE["spleeter"]

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        path = tmp.name

    try:
        prediction = separator.separate(np.expand_dims(data, axis=1))
        vocals = prediction.get("vocals")
        accomp = prediction.get("accompaniment")

        feats = {}
        if vocals is not None:
            vocal_rms = float(np.sqrt(np.mean(vocals ** 2)))
            feats["spleeter_vocal_rms"] = vocal_rms
            if accomp is not None:
                accomp_rms = float(np.sqrt(np.mean(accomp ** 2)))
                feats["spleeter_accomp_rms"] = accomp_rms
                feats["spleeter_vocal_dominance"] = float(vocal_rms / (vocal_rms + accomp_rms + 1e-8))
        return feats
    finally:
        Path(path).unlink(missing_ok=True)


# ============================================================
# 20. DisVoice — 임상 음성 특징
# ============================================================

def _extract_disvoice(audio_bytes: bytes) -> dict:
    from disvoice.glottal import Glottal
    from disvoice.phonation import Phonation
    import tempfile
    import soundfile as sf

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        data, sr = sf.read(BytesIO(audio_bytes))
        if data.ndim > 1:
            data = data.mean(axis=1)
        sf.write(tmp.name, data, sr)
        path = tmp.name

    feats = {}
    try:
        # Glottal features (성문 특징)
        glottal = Glottal()
        gfeats = glottal.extract_features_file(path, static=True, fmt="numpy")
        if gfeats is not None and len(gfeats) > 0:
            feats["disvoice_glottal_mean"] = float(np.mean(gfeats))
            feats["disvoice_glottal_std"] = float(np.std(gfeats))
    except Exception:
        pass

    try:
        # Phonation features (발성)
        phonation = Phonation()
        pfeats = phonation.extract_features_file(path, static=True, fmt="numpy")
        if pfeats is not None and len(pfeats) > 0:
            feats["disvoice_phonation_mean"] = float(np.mean(pfeats))
            feats["disvoice_phonation_std"] = float(np.std(pfeats))
    except Exception:
        pass

    Path(path).unlink(missing_ok=True)
    return feats


# ============================================================
# 21. Resemblyzer — 256-dim 화자 임베딩 (기존 통합 그대로)
# ============================================================

def _extract_resemblyzer(audio_bytes: bytes) -> dict:
    from resemblyzer import VoiceEncoder, preprocess_wav
    import librosa

    if "resemblyzer" not in _CACHE:
        _CACHE["resemblyzer"] = VoiceEncoder("cpu", verbose=False)
    encoder = _CACHE["resemblyzer"]

    y, _ = librosa.load(BytesIO(audio_bytes), sr=16000, mono=True, duration=90.0)
    wav = preprocess_wav(y, source_sr=16000)
    if len(wav) < 16000:
        raise ValueError("음원이 너무 짧습니다")
    emb = encoder.embed_utterance(wav)

    feats = {}
    feats["resemblyzer_embedding"] = emb.tolist()  # 256-dim
    feats["resemblyzer_embedding_norm"] = float(np.linalg.norm(emb))
    return feats


# ============================================================
# 통합 진입점
# ============================================================

def extract_all_pro(
    audio_bytes: bytes,
    use_demucs: bool = True,  # 보컬 분리 — 정확도 향상 (CPU 30~60s)
    use_heavy_models: bool = True,  # HuBERT/ECAPA/Emotion — 무거움
    auto_trim: bool = True,  # 자동 스마트 트리밍 — 긴 음원도 안전 처리
    trim_duration: float = 60.0,  # 추출할 구간 길이 (초)
) -> dict:
    """풍부 통합 분석 — 가능한 모든 도구 호출 (graceful fallback).

    Args:
        audio_bytes: 원본 오디오 바이트 (어떤 길이든 OK — 1시간이든 30초든)
        use_demucs: 보컬 분리 적용 여부 (정확도 ↑)
        use_heavy_models: 무거운 모델 (HuBERT 등) 사용 여부
        auto_trim: 긴 음원 자동 트리밍 (기본 ON — 메모리 안전)
        trim_duration: 트리밍 후 구간 길이 (기본 60초)

    Returns:
        통합 feature dict (실패한 도구는 _error_* 키로 표시)
    """
    # 0) 스마트 트리밍 — 긴 음원에서 보컬 풍부 60초 구간 자동 선택
    #    사용자는 어떤 길이 음원이든 그대로 업로드 가능
    if auto_trim:
        original_size = len(audio_bytes)
        audio_bytes = smart_trim_audio(audio_bytes, target_duration=trim_duration)
        trimmed_size = len(audio_bytes)
        if trimmed_size < original_size * 0.9:
            print(f"[AUTO_TRIM] 음원 자동 축소: "
                  f"{original_size/1024/1024:.1f}MB → {trimmed_size/1024/1024:.1f}MB")

    # 1) Demucs 보컬 분리 (전처리 — 모든 후속 도구에 보컬만 전달)
    working_bytes = audio_bytes
    demucs_status = "skipped"
    if use_demucs:
        vocals = separate_vocal_demucs(audio_bytes)
        if vocals is not None:
            import soundfile as sf
            buf = BytesIO()
            sf.write(buf, vocals, 22050, format="WAV")
            working_bytes = buf.getvalue()
            demucs_status = "success"
        else:
            demucs_status = "failed"

    # 2) 각 도구 호출 — graceful fallback
    all_feats = {}
    all_feats["_demucs_status"] = demucs_status

    # v2.4 안전 셋 — 14개 검증된 AI 도구 (빌드 보장)
    extractors = [
        # 음향 기본
        ("librosa", _extract_librosa),
        ("parselmouth", _extract_parselmouth),
        ("crepe", _extract_crepe),
        ("opensmile", _extract_opensmile),
        # 음성 활성
        ("silero_vad", _extract_silero_vad),
        # 임베딩 (Resemblyzer)
        ("resemblyzer", _extract_resemblyzer),
        # MIDI 분석 (BasicPitch 없으면 graceful fail)
        ("pretty_midi", _extract_pretty_midi),
    ]

    if use_heavy_models:
        extractors.extend([
            # Transformers 임베딩 (3종)
            ("hubert", _extract_hubert),
            ("wav2vec", _extract_wav2vec),
            ("wavlm", _extract_wavlm),
            # SpeechBrain (감정 + ECAPA)
            ("speechbrain_ecapa", _extract_speechbrain_ecapa),
            ("speechbrain_emotion", _extract_speechbrain_emotion),
            # Whisper 한국어 가사
            ("whisper", _extract_whisper),
            # Round 2 — Music21 음악 이론 (조성·음역대)
            ("music21", _extract_music21),
        ])

    for name, fn in extractors:
        result = _safe_call(name, fn, working_bytes)
        all_feats.update(result)

    # 3) 메타 정보 — demucs도 별도 도구로 카운트 (전처리이지만 사용자 가시화)
    succeeded = [
        name for name, _ in extractors
        if not any(k.startswith(f"_error_{name}") for k in all_feats.keys())
    ]
    failed = [
        name for name, _ in extractors
        if any(k.startswith(f"_error_{name}") for k in all_feats.keys())
    ]

    # demucs를 도구 목록에 명시적으로 추가
    if demucs_status == "success":
        succeeded = ["demucs"] + succeeded
    elif demucs_status == "failed":
        failed = ["demucs"] + failed

    all_feats["_meta_tools_succeeded"] = succeeded
    all_feats["_meta_tools_failed"] = failed
    all_feats["_meta_feature_count"] = len([k for k in all_feats.keys() if not k.startswith("_")])

    return all_feats


# ============================================================
# 헬퍼 — 기존 4축 측정값과 호환되는 dict로 변환
# ============================================================

def to_legacy_measurements(pro_feats: dict) -> dict:
    """풍부 feature dict → vocal_mbti.py 호환 12개 측정값."""
    legacy = {}

    # spectral_centroid_hz
    legacy["spectral_centroid_hz"] = pro_feats.get(
        "librosa_spectral_centroid_mean_hz", 1800.0
    )

    # chest_voice_ratio (저주파 에너지 비율 — 근사)
    rolloff = pro_feats.get("librosa_spectral_rolloff_85_hz", 3000.0)
    legacy["chest_voice_ratio"] = float(np.clip((3500 - rolloff) / 2000, 0, 1))

    # formants — Parselmouth 우선, fallback librosa
    legacy["formant_1_hz"] = pro_feats.get("praat_formant_1_mean_hz", 600.0)
    legacy["formant_2_hz"] = pro_feats.get("praat_formant_2_mean_hz", 1500.0)
    if "praat_formant_3_mean_hz" in pro_feats:
        legacy["formant_3_hz"] = pro_feats["praat_formant_3_mean_hz"]

    # nasal_resonance_ratio (근사)
    legacy["nasal_resonance_ratio"] = 0.5  # librosa로 별도 계산 가능

    # breathiness (spectral flatness)
    flat = pro_feats.get("librosa_spectral_flatness_mean", 0.1)
    legacy["breathiness"] = float(np.clip(flat * 10, 0, 1))

    # HNR — Praat 우선
    legacy["hnr_db"] = pro_feats.get("praat_hnr_db", 20.0)

    # dynamic_range_db
    legacy["dynamic_range_db"] = pro_feats.get("librosa_dynamic_range_db", 15.0)

    # attack_sharpness
    onset_mean = pro_feats.get("librosa_onset_mean", 1.5)
    legacy["attack_sharpness"] = float(np.clip(onset_mean / 3, 0, 1))

    # loudness_smoothness
    rms_std = pro_feats.get("librosa_rms_std_db", 5.0)
    rms_mean = abs(pro_feats.get("librosa_rms_mean_db", -20.0))
    legacy["loudness_smoothness"] = float(np.clip(1 - rms_std / max(rms_mean, 1), 0, 1))

    # climax_building / energy_change_rate — Essentia dynamic_complexity로 근사
    dyn_complex = pro_feats.get("essentia_lowlevel_dynamic_complexity", 0.5)
    legacy["climax_building"] = float(np.clip(dyn_complex, 0, 1))
    legacy["energy_change_rate"] = float(np.clip(dyn_complex * 0.8, 0, 1))

    # Jitter/Shimmer 보너스
    if "praat_jitter_local" in pro_feats:
        legacy["jitter_local"] = pro_feats["praat_jitter_local"]
    if "praat_shimmer_local" in pro_feats:
        legacy["shimmer_local"] = pro_feats["praat_shimmer_local"]

    return legacy


if __name__ == "__main__":
    # 자체 테스트용
    print("audio_extractor_pro v2.3 - 11종 AI 도구 통합")
    print("사용: extract_all_pro(audio_bytes)")
