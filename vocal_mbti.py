"""
vocal_mbti.py — 보컬 MBTI 코드 체계 (모델 v2 핵심)
=====================================================

목적:
    음원 측정값을 4축 16타입의 보컬 MBTI 코드로 자동 변환.
    회사 헌법 정합: 단일 점수 산출 X, 차원별 독립 분류.

4축 정의:
    Axis 1 — Tone Brightness: Bright (B) ↔ Dark (D)
    Axis 2 — Tone Weight: Warm (W) ↔ Dry (R)
    Axis 3 — Energy Direction: Outward (O) ↔ Inward (I)
    Axis 4 — Expression Style: Peak (P) ↔ Subtle (S)

마마무 4인 기준 코드:
    솔라  = BWOP (Bright-Warm-Outward-Peak)
    휘인  = BWIS (Bright-Warm-Inward-Subtle)
    화사  = DWOP (Dark-Warm-Outward-Peak)
    문별  = BRIS (Bright-Dry-Inward-Subtle)

회사 헌법 정합:
    - 코드 4글자는 분류일 뿐, 종합 점수 아님
    - 백분위 숫자는 "이 타입 내부에서의 희소성" — 단일 판정 기준 X
    - 양쪽 꼬리 (Bright 끝 + Dark 끝, 양쪽 모두 outlier 가능)

작성일: 2026-05-12 (v2 통합 시스템 핵심)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ============================================================
# 1. 4축 정의 + 마마무 기준값
# ============================================================

AXIS_NAMES = {
    1: ("Brightness", "Bright (B)", "Dark (D)"),
    2: ("Weight", "Warm (W)", "Dry (R)"),
    3: ("Direction", "Outward (O)", "Inward (I)"),
    4: ("Style", "Peak (P)", "Subtle (S)"),
}

# K-POP 보컬리스트 9인 기준 코드
# 마마무 4인: 2026-05-18 RBW 음원으로 gold-fit (Phase 5 검증 결과 반영)
# 타 5인: 추정값, 등록 후 측정으로 보정 예정
#
# v2.5 — Phase 5 갱신 사항 (gold-fit blend=1.0):
#   - 마마무 4인 모두 stem-level에서 *OP (Outward+Peak) 영역으로 분류
#   - 가설(휘인 BWIS / 문별 BRIS)은 verse·dynamics 인상 — stem 평균과 미스매치
#   - 4축 정밀 수치로 차별화: 휘인 D=0.52(Outward 경계), 문별 B=0.38(Dark)
#   - 멤버-aggregate metric에서 4/4 코드 일치 + 4/4 본인 top1 매칭 PASS
KPOP_VOCALIST_REFERENCE = {
    # ─ 마마무 4인 (RBW gold-fit 2026-05-18, 원본 measure_* 함수 출력 기반) ─
    "솔라": {"code": "BWOP", "brightness": 0.544, "weight": 0.368,
            "direction": 0.626, "style": 0.740,
            "description": "청량한 따뜻함의 외향적 정점 — 메탈릭 광택 + 후렴 폭발 (RBW측정 n=8)"},
    "휘인": {"code": "BWIP", "brightness": 0.548, "weight": 0.320,
            "direction": 0.467, "style": 0.664,
            "description": "청량한 따뜻함의 내향적 임팩트 — Inward 경계(0.47), 가설(BWIS)→BWIP로 (RBW측정 n=8)"},
    "화사": {"code": "BWOP", "brightness": 0.501, "weight": 0.491,
            "direction": 0.678, "style": 0.786,
            "description": "B/D 임계 + 따뜻함의 외향적 정점 — 흉성 두꺼움이 가설(DWOP)보다 약하게 측정 (RBW측정 n=14)"},
    "문별": {"code": "DWOP", "brightness": 0.382, "weight": 0.401,
            "direction": 0.700, "style": 0.943,
            "description": "묵직한 외향적 정점 — 가설(BRIS)과 다르게 stem-level에선 강한 Peak (RBW측정 n=6)"},
    # ─ 타 K-POP 여자 보컬 5인 (다양성 확장 — 4축 추정값, 등록 후 측정으로 보정) ─
    "태연": {"code": "BWOP", "brightness": 0.70, "weight": 0.35,
            "direction": 0.75, "style": 0.75,
            "description": "청량한 따뜻함의 외향적 정점 — 감성 발라드의 정상급 표준"},
    "아이유": {"code": "BWIS", "brightness": 0.60, "weight": 0.30,
            "direction": 0.40, "style": 0.55,
            "description": "청량한 따뜻함의 내향적 다재다능 — 발라드와 팝의 경계 표현"},
    "백예린": {"code": "DWIS", "brightness": 0.35, "weight": 0.30,
            "direction": 0.35, "style": 0.30,
            "description": "묵직한 따뜻함의 내향적 R&B — 진폭 작은 정밀 표현"},
    "권진아": {"code": "BWIS", "brightness": 0.55, "weight": 0.28,
            "direction": 0.25, "style": 0.25,
            "description": "청량한 따뜻함의 내향적 잔잔함 — 듀엣형 받쳐주는 색"},
    "비비": {"code": "DWOP", "brightness": 0.30, "weight": 0.40,
            "direction": 0.65, "style": 0.70,
            "description": "묵직한 따뜻함의 외향적 클라이맥스 — 차별화된 어두운 색깔"},
}

# Backward compatibility — 기존 코드가 MAMAMOO_REFERENCE 참조하는 곳 대응
MAMAMOO_REFERENCE = KPOP_VOCALIST_REFERENCE

# 16타입 설명
TYPE_DESCRIPTIONS = {
    "BWOP": "솔라형 — 청량·따뜻·외향·정점. K-POP 후렴 폭발 표준",
    "BWOS": "청량·따뜻·외향·정밀. 외향적이면서도 디테일 강함",
    "BWIP": "청량·따뜻·내향·정점. 끌어들이면서 강한 임팩트",
    "BWIS": "휘인형 — 청량·따뜻·내향·정밀. 섬세한 정점의 정의",
    "BROP": "청량·건조·외향·정점. 시원시원한 보이쉬 외향",
    "BROS": "청량·건조·외향·정밀. 신선한 외향적 디테일",
    "BRIP": "청량·건조·내향·정점. 보이쉬한 임팩트",
    "BRIS": "문별형 — 청량·건조·내향·정밀. 저음 화음 받침형",
    "DWOP": "화사형 — 묵직·따뜻·외향·정점. 흉성 캐릭터 보이스",
    "DWOS": "묵직·따뜻·외향·정밀. 묵직하면서 정교한 표현",
    "DWIP": "묵직·따뜻·내향·정점. 깊은 흡인력 + 강한 임팩트",
    "DWIS": "묵직·따뜻·내향·정밀. R&B 발라드 정점 유형",
    "DROP": "묵직·건조·외향·정점. 거친 카리스마 외향",
    "DROS": "묵직·건조·외향·정밀. 묵직한 외향적 디테일",
    "DRIP": "묵직·건조·내향·정점. 깊고 무거운 임팩트",
    "DRIS": "묵직·건조·내향·정밀. 음울한 정밀 보컬",
}


# ============================================================
# 2. 측정값 → 4축 점수 산출
# ============================================================

@dataclass
class AxisScores:
    """4축 점수 (각 0.0~1.0)."""
    brightness: float = 0.5      # 0=Dark, 1=Bright
    weight: float = 0.5          # 0=Warm, 1=Dry
    direction: float = 0.5       # 0=Inward, 1=Outward
    style: float = 0.5           # 0=Subtle, 1=Peak
    confidence: float = 1.0      # 측정 신뢰도


def measure_brightness(measurements: Dict) -> float:
    """
    축 1: Tone Brightness 측정.

    v2.1 개선:
    - 한국 여자 보컬 spectral centroid 분포(1000~2800Hz)에 맞춤
    - 흉성 비율에 더 큰 가중치 (벨팅 고주파 잡음 강건성)

    근거:
    - Spectral centroid 높음 = 밝음 (단, 잡음 영향 받음)
    - 흉성 비율 높음 = 어두움 (가장 강력한 다크니스 지표)
    - F2/F1 비율 높음 = 밝음
    """
    factors = []
    weights = []

    # 1. Spectral centroid (한국 여자 1000=어두움, 2800=밝음으로 재조정)
    centroid = measurements.get("spectral_centroid_hz", 1800)
    factors.append(np.clip((centroid - 1000) / 1800, 0, 1))
    weights.append(1.0)

    # 2. 흉성 비율 (높을수록 어두움) — 가중치 ↑
    chest_ratio = measurements.get("chest_voice_ratio", 0.5)
    factors.append(1.0 - chest_ratio)
    weights.append(2.0)  # 흉성이 가장 강력한 다크니스 지표

    # 3. Formant F2/F1 ratio (높을수록 밝음, 일반 1.5~3.5)
    f1 = measurements.get("formant_1_hz", 600)
    f2 = measurements.get("formant_2_hz", 1500)
    if f1 > 0:
        ratio = f2 / f1
        factors.append(np.clip((ratio - 1.5) / 2.0, 0, 1))
        weights.append(0.8)

    if factors:
        return float(np.average(factors, weights=weights))
    return 0.5


def measure_weight(measurements: Dict) -> float:
    """
    축 2: Tone Weight (Warm vs Dry).

    v2.2 개선:
    - F3 위치 정밀 활용 (Parselmouth)
    - F2/F1 비율로 구강 형태 추정

    근거:
    - 비강 공명 비율 높음 = 따뜻 (Warm)
    - 호흡성 높음 = 따뜻
    - F3 낮음 (~2400Hz 아래) = 따뜻
    - F2/F1 비율 낮음 = 어두운/따뜻
    """
    factors = []
    weights = []

    # 1. 비강 공명 (높을수록 Warm = 0 방향)
    nasal = measurements.get("nasal_resonance_ratio", 0.5)
    factors.append(1.0 - nasal)
    weights.append(1.2)

    # 2. 호흡성 (높을수록 Warm)
    breathiness = measurements.get("breathiness", 0.5)
    factors.append(1.0 - breathiness)
    weights.append(0.8)

    # 3. HNR (높을수록 Dry)
    hnr = measurements.get("hnr_db", 20)
    factors.append(np.clip((hnr - 15) / 15, 0, 1))
    weights.append(0.7)

    # 4. F3 위치 (있을 때 — Parselmouth) — 낮으면 Warm
    f3 = measurements.get("formant_3_hz", None)
    if f3 is not None:
        # F3: 2400Hz=Warm, 3200Hz=Dry
        factors.append(np.clip((f3 - 2400) / 800, 0, 1))
        weights.append(1.0)

    if factors:
        return float(np.average(factors, weights=weights))
    return 0.5


def measure_direction(measurements: Dict) -> float:
    """
    축 3: Energy Direction (Outward vs Inward).

    v2.2 개선: MR 제거 음원의 압축 다이내믹스 강건성
    - Jitter/Shimmer (Parselmouth)로 발성 강도 추정
    - HNR로 발성 압력 추정
    - 압축된 음원에서도 측정 가능한 지표 추가

    근거:
    - Dynamic range 높음 = Outward
    - Attack 강함 = Outward
    - Shimmer 높음 = 강한 발성 = Outward
    - F1 위치 높음 (입 크게 벌림) = Outward
    """
    factors = []
    weights = []

    # 1. Dynamic range (낮은 임계값으로 조정 — MR 제거 음원 압축 고려)
    dyn_range = measurements.get("dynamic_range_db", 20)
    factors.append(np.clip((dyn_range - 5) / 20, 0, 1))
    weights.append(0.8)

    # 2. Attack sharpness
    attack = measurements.get("attack_sharpness", 0.5)
    factors.append(attack)
    weights.append(1.0)

    # 3. Loudness smoothness (낮을수록 Outward)
    smoothness = measurements.get("loudness_smoothness", 0.5)
    factors.append(1.0 - smoothness)
    weights.append(0.6)

    # 4. Shimmer (Parselmouth) — 높음 = 강한 발성 = Outward
    shimmer = measurements.get("shimmer_local", None)
    if shimmer is not None:
        # 일반 0.01~0.10. 높을수록 Outward
        factors.append(np.clip(shimmer * 15, 0, 1))
        weights.append(1.2)  # 압축 음원에서도 신뢰 가능한 지표

    # 5. F1 위치 (입 크게 벌리면 F1 높아짐, 700Hz 이상=Outward)
    f1 = measurements.get("formant_1_hz", 600)
    factors.append(np.clip((f1 - 500) / 400, 0, 1))
    weights.append(0.7)

    if factors:
        return float(np.average(factors, weights=weights))
    return 0.5


def measure_style(measurements: Dict) -> float:
    """
    축 4: Expression Style (Peak vs Subtle).

    v2.2 개선: 압축 음원 강건성
    - Spectral energy variance (스펙트럼 변동성) 추가
    - Jitter로 보컬 표현력 추정

    근거:
    - 클라이맥스 구축력 높음 = Peak
    - Jitter 높음 = 표현력 큼 = Peak
    - HNR 낮음 = 거친 음색 = Peak
    - 균등한 빌드업 = Subtle
    """
    factors = []
    weights = []

    # 1. 클라이맥스 구축력
    climax = measurements.get("climax_building", 0.5)
    factors.append(climax)
    weights.append(1.0)

    # 2. 에너지 변화율 (낮은 임계값)
    energy_change_rate = measurements.get("energy_change_rate", 0.5)
    factors.append(np.clip(energy_change_rate * 1.5, 0, 1))
    weights.append(0.8)

    # 3. Loudness smoothness (낮을수록 Peak)
    smoothness = measurements.get("loudness_smoothness", 0.5)
    factors.append(1.0 - smoothness)
    weights.append(0.6)

    # 4. Jitter (Parselmouth) — 높음 = 표현력 = Peak
    jitter = measurements.get("jitter_local", None)
    if jitter is not None:
        # 일반 0.005~0.030. 높을수록 Peak
        factors.append(np.clip(jitter * 35, 0, 1))
        weights.append(1.0)

    # 5. HNR — 낮음 = 거친 음색 = Peak (벨팅·샤우팅)
    hnr = measurements.get("hnr_db", 20)
    factors.append(np.clip(1.0 - (hnr - 5) / 25, 0, 1))
    weights.append(0.9)

    if factors:
        return float(np.average(factors, weights=weights))
    return 0.5


# ============================================================
# 3. 4축 점수 → 4글자 코드
# ============================================================

def scores_to_code(scores: AxisScores) -> str:
    """4축 점수를 4글자 MBTI 코드로 변환."""
    char_1 = "B" if scores.brightness >= 0.5 else "D"
    char_2 = "W" if scores.weight <= 0.5 else "R"  # 0=Warm, 1=Dry
    char_3 = "O" if scores.direction >= 0.5 else "I"
    char_4 = "P" if scores.style >= 0.5 else "S"
    return f"{char_1}{char_2}{char_3}{char_4}"


def code_to_description(code: str) -> str:
    """4글자 코드를 설명으로 변환."""
    return TYPE_DESCRIPTIONS.get(code, "알 수 없는 타입")


# ============================================================
# 4. 통합 결과 — VocalMBTIResult
# ============================================================

@dataclass
class CelebMatch:
    """셀럽 매칭 결과 — 4인 + 화사."""
    name: str
    code: str
    similarity_percent: float  # 0~100
    distance: float            # 정규화 거리


@dataclass
class VocalMBTIResult:
    """v2 통합 결과 — 5프레임 표시용."""

    # 4축 점수
    axis_scores: AxisScores

    # 4글자 코드
    code: str
    code_description: str

    # 타입 내부 백분위 (회사 헌법: 종합 점수 아님)
    type_percentile: float

    # 셀럽 매칭 (마마무 4인)
    celeb_matches: List[CelebMatch] = field(default_factory=list)

    # 5프레임 메시지
    frame_1_attention: str = ""    # "당신은 평범하지 않다"
    frame_2_code_intro: str = ""   # 코드 한 줄 설명
    frame_3_rarity: str = ""       # 희소성 순위
    frame_4_celeb: str = ""        # 셀럽 매칭 메시지
    frame_5_emotional: str = ""    # 감정 트리거 메시지

    # outlier 차원 (회사 헌법 OR 논리)
    outlier_high_dimensions: List[str] = field(default_factory=list)
    outlier_low_dimensions: List[str] = field(default_factory=list)

    # 고유성 점수 (회사 헌법 핵심 — 닮음이 아닌 다름이 가치)
    uniqueness: Optional[Dict] = None

    # 신뢰도 메타데이터
    confidence: float = 1.0
    measurements_count: int = 0


# ============================================================
# 5. 셀럽 매칭 — 마마무 4인 거리 계산
# ============================================================

# 마마무 4인 = 골드 스탠다드 (RBW 검증 통과). 셀럽 매칭에서 우선시.
PRIMARY_MEMBERS = {"솔라", "휘인", "화사", "문별"}
PRIMARY_BOOST = 1.20  # 마마무 4인 거리 ÷1.20 (= 17% 가까이 보임)


def compute_celeb_matches(scores: AxisScores) -> List[CelebMatch]:
    """4축 점수와 마마무 4인 기준값의 거리로 매칭.

    v2.5 (Phase 5 갱신): 마마무 4인은 PRIMARY_BOOST=1.20 적용해 거리 ↓.
    이유: RBW 음원으로 검증된 골드 스탠다드이므로 캐스팅 판단의 1차 기준이 되어야 함.
    확장 5인(태연·아이유·백예린·권진아·비비)은 추정값 기반 보조 매칭.
    """
    matches = []
    user_vector = np.array([scores.brightness, scores.weight,
                            scores.direction, scores.style])

    for name, ref in MAMAMOO_REFERENCE.items():
        ref_vector = np.array([ref["brightness"], ref["weight"],
                              ref["direction"], ref["style"]])
        distance = float(np.linalg.norm(user_vector - ref_vector))
        if name in PRIMARY_MEMBERS:
            distance = distance / PRIMARY_BOOST  # 마마무 4인 우선
        # 거리 → 유사도 변환 (0~100%)
        # 최대 거리 √4 ≈ 2.0
        similarity = max(0, 100 * (1 - distance / 2.0))
        matches.append(CelebMatch(
            name=name,
            code=ref["code"],
            similarity_percent=similarity,
            distance=distance,
        ))

    # 유사도 높은 순으로 정렬
    matches.sort(key=lambda m: -m.similarity_percent)
    return matches


# ============================================================
# 6. 5프레임 메시지 생성
# ============================================================

def generate_frame_messages(
    result: VocalMBTIResult, has_outlier: bool
) -> None:
    """결과에 5프레임 메시지 자동 생성. 고유성(uniqueness) 중심으로 톤 정렬."""

    # 고유성 점수 활용
    u = result.uniqueness or {}
    u_score = u.get("score", 50)

    # Frame 1 — 주의 환기 (고유성 기반)
    if u_score >= 80:
        result.frame_1_attention = "기존 K-POP에서 보기 힘든 영역의 목소리입니다"
    elif u_score >= 60:
        result.frame_1_attention = "당신의 목소리에 남다른 점이 있습니다"
    elif has_outlier:
        result.frame_1_attention = "일부 차원에서 outlier가 감지됐습니다"
    else:
        result.frame_1_attention = "당신의 목소리를 분석했습니다"

    # Frame 2 — 코드 소개
    result.frame_2_code_intro = (
        f"보컬 코드: {result.code}-{int(result.type_percentile):02d}\n"
        f"{result.code_description}"
    )

    # Frame 3 — 희소성
    pct = result.type_percentile
    if pct >= 99:
        result.frame_3_rarity = "이 타입 안에서 상위 1% — 매우 희귀한 보컬"
    elif pct >= 95:
        result.frame_3_rarity = "이 타입 안에서 상위 5% — 뚜렷한 outlier"
    elif pct >= 75:
        result.frame_3_rarity = "이 타입 안에서 상위 25% — 평균보다 뚜렷"
    else:
        result.frame_3_rarity = "이 타입 안에서 평균 범위"

    # Frame 4 — 고유성 (닮음이 아닌 다름 강조)
    closest = u.get("closest_reference", "")
    min_dist = u.get("min_reference_distance", 0)
    if u_score >= 80:
        result.frame_4_celeb = (
            f"기존 가수 영역 밖 — 발굴 가치 매우 높음\n"
            f"가장 가까운 기존 가수도 {int(min_dist*100)}% 다름"
        )
    elif u_score >= 60:
        result.frame_4_celeb = (
            f"독특한 영역 — {closest}와도 {int(min_dist*100)}% 차이"
        )
    else:
        result.frame_4_celeb = (
            f"기존 가수와 유사 영역 — 가장 가까움: {closest}\n"
            f"차별화 가능 차원 추가 검토 필요"
        )

    # Frame 5 — 감정 트리거 (고유성 톤 정렬)
    if u_score >= 80:
        result.frame_5_emotional = (
            f"기존 K-POP에 없던 새로운 영역. {result.code} 유형의 진짜 신선함."
        )
    elif u_score >= 60:
        result.frame_5_emotional = (
            f"당신의 보컬은 {result.code} 유형 안에서도 독특한 색을 갖고 있습니다"
        )
    else:
        emotional_msgs = {
            "BWOP": "청량한 햇살의 외향성. 기존 솔라형 영역",
            "BWIS": "따뜻한 속삭임의 정밀. 기존 휘인형 영역",
            "DWOP": "깊은 흉성의 압도력. 기존 화사형 영역",
            "BRIS": "건조하고 보이쉬. 기존 문별형 영역",
        }
        result.frame_5_emotional = emotional_msgs.get(
            result.code,
            f"{result.code} 유형 — 기존 영역과의 차별점 추가 검토 필요"
        )


# ============================================================
# 6.5. 고유성 점수 — 회사 헌법 정합 핵심 지표
# ============================================================

def compute_uniqueness(scores: AxisScores) -> Dict:
    """기존 K-POP 가수와 얼마나 다른가 = 고유성 점수.

    회사 헌법:
    - 닮음 = 템플릿 복사 = 캐스팅 가치 낮음
    - 다름 = 새로운 천재 가능성 = 캐스팅 가치 높음

    계산:
        1. 축 극단성 (max |axis - 0.5|) — OR 논리 (한 차원이라도 극단)
        2. 마마무 4인과의 평균 거리 (4축 공간 유클리드)
        3. 마마무 4인 중 최단 거리 (가장 가까운 가수와도 멀면 진짜 outlier)

    Returns:
        {
            "score": 0~100 (고유성 점수),
            "tier": str (영역 분류),
            "axis_extremeness": float,
            "min_reference_distance": float,
            "avg_reference_distance": float,
            "closest_reference": str,
        }
    """
    # 1. 축 극단성 — OR 논리 (가장 극단적인 축이 가치)
    axis_distances_from_center = [
        abs(scores.brightness - 0.5),
        abs(scores.weight - 0.5),
        abs(scores.direction - 0.5),
        abs(scores.style - 0.5),
    ]
    max_extremeness = max(axis_distances_from_center) * 2  # 0~1
    avg_extremeness = (sum(axis_distances_from_center) / 4) * 2  # 0~1

    # 2. 마마무 4인과의 거리 (4축 유클리드 공간)
    ref_distances = {}
    for name, ref in MAMAMOO_REFERENCE.items():
        dist = np.sqrt(
            (scores.brightness - ref["brightness"]) ** 2 +
            (scores.weight - ref["weight"]) ** 2 +
            (scores.direction - ref["direction"]) ** 2 +
            (scores.style - ref["style"]) ** 2
        )
        # 최대 거리 = sqrt(4) = 2, 정규화 0~1
        ref_distances[name] = float(dist / 2.0)

    min_dist = min(ref_distances.values())
    avg_dist = sum(ref_distances.values()) / len(ref_distances)
    closest_member = min(ref_distances, key=ref_distances.get)

    # 3. 종합 고유성 점수
    # - 축 극단성 50% (얼마나 평범하지 않은가)
    # - 레퍼런스로부터 거리 50% (얼마나 기존 가수와 다른가)
    uniqueness_raw = (max_extremeness * 0.5) + (min_dist * 0.5)
    uniqueness_score = float(np.clip(uniqueness_raw * 100, 0, 100))

    # 4. 영역 분류
    if uniqueness_score >= 80:
        tier = "극히 희귀"
        tier_desc = "기존 K-POP에서 거의 볼 수 없는 영역. 발굴 가치 매우 높음"
        tier_color = "extreme"
    elif uniqueness_score >= 60:
        tier = "독특"
        tier_desc = "기존 가수들과 뚜렷이 구별되는 영역. 추가 검토 가치"
        tier_color = "high"
    elif uniqueness_score >= 40:
        tier = "차별 가능"
        tier_desc = "일부 차원에서 차별점 존재. 잠재력 있음"
        tier_color = "medium"
    else:
        tier = "평범"
        tier_desc = "기존 K-POP 가수와 유사 영역. 차별화 어려움"
        tier_color = "low"

    return {
        "score": uniqueness_score,
        "tier": tier,
        "tier_desc": tier_desc,
        "tier_color": tier_color,
        "axis_extremeness": float(max_extremeness),
        "avg_extremeness": float(avg_extremeness),
        "min_reference_distance": min_dist,
        "avg_reference_distance": avg_dist,
        "closest_reference": closest_member,
        "all_reference_distances": ref_distances,
    }


# ============================================================
# 7. 통합 분석 진입점
# ============================================================

def analyze_vocal_mbti(
    measurements: Dict,
    outlier_high: Optional[List[str]] = None,
    outlier_low: Optional[List[str]] = None,
) -> VocalMBTIResult:
    """
    음원 측정값 dict를 받아 보컬 MBTI 결과 생성.

    Args:
        measurements: audio_v2 + vocal_ability_analyzer 측정 결과
            (spectral_centroid_hz, chest_voice_ratio, formant_1_hz, ...)
        outlier_high: 초우월 outlier 차원 ID 리스트
        outlier_low: 초이질 outlier 차원 ID 리스트

    Returns:
        VocalMBTIResult — 5프레임 표시 준비된 결과
    """
    # 4축 점수 산출
    scores = AxisScores(
        brightness=measure_brightness(measurements),
        weight=measure_weight(measurements),
        direction=measure_direction(measurements),
        style=measure_style(measurements),
    )

    # 4글자 코드
    code = scores_to_code(scores)
    description = code_to_description(code)

    # 셀럽 매칭
    celeb_matches = compute_celeb_matches(scores)

    # 타입 내부 백분위 (각 축 점수의 평균 거리 → 백분위 변환)
    # 회사 헌법: 종합 점수 아닌 "이 타입 안에서의 희소성"으로만 해석
    type_percentile = float(50 + 50 * (
        abs(scores.brightness - 0.5) +
        abs(scores.weight - 0.5) +
        abs(scores.direction - 0.5) +
        abs(scores.style - 0.5)
    ) / 2.0)
    type_percentile = min(99.9, max(50, type_percentile))

    # outlier 차원 정리
    out_high = outlier_high or []
    out_low = outlier_low or []
    has_outlier = len(out_high) + len(out_low) > 0

    # 고유성 점수 계산 (회사 헌법 핵심 지표)
    uniqueness = compute_uniqueness(scores)

    result = VocalMBTIResult(
        axis_scores=scores,
        code=code,
        code_description=description,
        type_percentile=type_percentile,
        celeb_matches=celeb_matches,
        outlier_high_dimensions=out_high,
        outlier_low_dimensions=out_low,
        uniqueness=uniqueness,
        measurements_count=len(measurements),
    )

    # 5프레임 메시지 자동 생성
    generate_frame_messages(result, has_outlier)

    return result


# ============================================================
# 7.5. 멤버-aggregate 분석 (Phase 5 검증 결과 반영)
# ============================================================
#
# Phase 5 — RBW 음원 검증 시 발견:
#   stem-level 단일 클립 분석은 inherent noise 크다.
#   같은 멤버의 여러 stem을 평균내야 안정적 코드 분류 가능.
#   → 신인 evaluation 시에도 후렴구 N개 클립을 묶어 평가해야 함.
#
# 이 API의 책임:
#   1. N개 measurements를 묶어 1개 aggregate measurements로 평균/중앙값
#   2. aggregate → 4축 → 코드 (이게 최종 verdict)
#   3. 클립별 개별 결과도 같이 반환 (투명성)
#   4. 4축 std로 일관성(stability) 평가
#   5. 코드 consensus (몇 % 클립이 aggregate code와 같았는가)
#   6. 신뢰도 등급 (n_clips + stability 기반)


@dataclass
class AggregateResult:
    """다중 클립 ensemble 결과 — 한 사람의 N개 클립 묶어 분석한 결과."""

    # 최종 verdict — aggregate measurements 기반
    aggregate: VocalMBTIResult

    # 각 클립별 개별 결과 (투명성)
    per_clip: List[VocalMBTIResult] = field(default_factory=list)

    # 4축 표준편차 (낮을수록 일관성 높음)
    axis_stddev: Dict[str, float] = field(default_factory=dict)

    # 코드 consensus (0~1) — aggregate code와 같은 클립 비율
    code_consensus: float = 1.0

    # 신뢰도
    n_clips: int = 0
    reliability_tier: str = "low"
    reliability_desc: str = ""

    # aggregate 방식
    aggregation_method: str = "axis_mean"  # "axis_mean" / "meas_mean" / "meas_median"


def aggregate_measurements(
    measurements_list: List[Dict],
    method: str = "mean",
) -> Dict:
    """N개 measurements dict를 1개로 통합.

    Args:
        measurements_list: 각 클립의 측정값 dict 리스트
        method: "mean" (평균) 또는 "median" (중앙값 — outlier 클립에 강건)

    Returns:
        통합된 measurements dict (모든 키의 평균값)

    Raises:
        ValueError: 빈 리스트 입력 시
    """
    if not measurements_list:
        raise ValueError("measurements_list cannot be empty")
    if len(measurements_list) == 1:
        return dict(measurements_list[0])

    # 모든 클립에 등장하는 키 수집
    all_keys = set()
    for m in measurements_list:
        if m: all_keys.update(m.keys())

    aggregated: Dict = {}
    for k in all_keys:
        vals = []
        for m in measurements_list:
            v = m.get(k)
            if v is None:
                continue
            # NaN 제외
            if isinstance(v, float) and v != v:
                continue
            vals.append(v)
        if not vals:
            continue
        # 모든 값이 수치형이면 통합, 아니면 첫 값 채택
        if all(isinstance(v, (int, float)) for v in vals):
            if method == "median":
                sorted_vals = sorted(vals)
                n = len(sorted_vals)
                aggregated[k] = (
                    sorted_vals[n // 2] if n % 2 == 1
                    else (sorted_vals[n // 2 - 1] + sorted_vals[n // 2]) / 2.0
                )
            else:  # mean (default)
                aggregated[k] = sum(vals) / len(vals)
        else:
            aggregated[k] = vals[0]
    return aggregated


def analyze_member_aggregate(
    measurements_list: List[Dict],
    method: str = "axis_mean",
    outlier_high: Optional[List[str]] = None,
    outlier_low: Optional[List[str]] = None,
) -> AggregateResult:
    """N개 측정값 → 멤버-aggregate 분석 결과.

    이 함수는 Phase 5 검증으로 입증된 패턴:
        같은 사람의 N개 클립을 묶어 평균 → 분류 → 안정적 결과.

    aggregation 순서가 결과에 영향:
        - axis_mean (권장, default): per-clip axis 계산 → axis 평균
          (KPOP_VOCALIST_REFERENCE 와 일관, Phase 5 검증된 방식)
        - meas_mean: measurements 평균 → axis 계산
          (가중치 비선형 함수라 axis_mean과 결과 다를 수 있음)

    Args:
        measurements_list: 클립별 measurements (1개 이상)
        method: "axis_mean" (권장) / "meas_mean" / "meas_median"
        outlier_high: aggregate에 적용할 초우월 차원 (옵션)
        outlier_low: aggregate에 적용할 초이질 차원 (옵션)

    Returns:
        AggregateResult — aggregate verdict + per-clip + stability + reliability
    """
    if not measurements_list:
        raise ValueError("measurements_list cannot be empty")

    # 1. 각 클립 개별 분석 (per_clip 결과 — 항상 계산)
    per_clip = [analyze_vocal_mbti(m) for m in measurements_list]

    # 2. Aggregate 산출 — method에 따라 두 가지 경로
    if method == "axis_mean":
        # 권장 경로: per-clip의 axis 점수를 평균 → reference와 같은 방식
        avg_b = float(np.mean([r.axis_scores.brightness for r in per_clip]))
        avg_w = float(np.mean([r.axis_scores.weight     for r in per_clip]))
        avg_d = float(np.mean([r.axis_scores.direction  for r in per_clip]))
        avg_s = float(np.mean([r.axis_scores.style      for r in per_clip]))
        agg_scores = AxisScores(brightness=avg_b, weight=avg_w, direction=avg_d, style=avg_s)
        agg_code = scores_to_code(agg_scores)
        agg_description = code_to_description(agg_code)
        agg_celeb = compute_celeb_matches(agg_scores)

        # 타입 내부 백분위 (단일 분석과 동일 공식)
        type_pct = float(50 + 50 * (
            abs(agg_scores.brightness - 0.5) +
            abs(agg_scores.weight - 0.5) +
            abs(agg_scores.direction - 0.5) +
            abs(agg_scores.style - 0.5)
        ) / 2.0)
        type_pct = min(99.9, max(50, type_pct))

        # 고유성 (회사 헌법 핵심 지표)
        uniq = compute_uniqueness(agg_scores)

        out_h = outlier_high or []
        out_l = outlier_low or []

        aggregate = VocalMBTIResult(
            axis_scores=agg_scores,
            code=agg_code,
            code_description=agg_description,
            type_percentile=type_pct,
            celeb_matches=agg_celeb,
            outlier_high_dimensions=out_h,
            outlier_low_dimensions=out_l,
            uniqueness=uniq,
            measurements_count=sum(r.measurements_count for r in per_clip) // len(per_clip),
        )
        generate_frame_messages(aggregate, has_outlier=bool(out_h or out_l))
    else:
        # meas_mean / meas_median 경로 — measurements 먼저 평균 후 분석
        mm = "median" if method == "meas_median" else "mean"
        agg_meas = aggregate_measurements(measurements_list, method=mm)
        aggregate = analyze_vocal_mbti(
            agg_meas,
            outlier_high=outlier_high,
            outlier_low=outlier_low,
        )

    # 3. 4축 표준편차 (일관성 평가)
    if len(per_clip) > 1:
        axis_stddev = {
            "brightness": float(np.std([r.axis_scores.brightness for r in per_clip])),
            "weight":     float(np.std([r.axis_scores.weight     for r in per_clip])),
            "direction":  float(np.std([r.axis_scores.direction  for r in per_clip])),
            "style":      float(np.std([r.axis_scores.style      for r in per_clip])),
        }
    else:
        axis_stddev = {"brightness": 0.0, "weight": 0.0, "direction": 0.0, "style": 0.0}

    # 4. 코드 consensus
    codes = [r.code for r in per_clip]
    agg_code = aggregate.code
    consensus = sum(1 for c in codes if c == agg_code) / len(codes)

    # 5. 신뢰도 등급 — n_clips × 4축 일관성 기반
    n = len(per_clip)
    max_std = max(axis_stddev.values()) if axis_stddev else 0.0
    if n >= 5 and max_std < 0.10 and consensus >= 0.8:
        tier = "very_high"
        desc = f"매우 높음 — {n}클립, 4축 일관성 우수(σ<0.10), 코드 합의 {int(consensus*100)}%"
    elif n >= 3 and max_std < 0.15 and consensus >= 0.6:
        tier = "high"
        desc = f"높음 — {n}클립, 일관성 양호(σ<0.15), 코드 합의 {int(consensus*100)}%"
    elif n >= 2:
        tier = "medium"
        desc = f"보통 — {n}클립이지만 일관성 부족(σ={max_std:.2f}). 추가 클립 권장"
    else:
        tier = "low"
        desc = "낮음 — 단일 클립. 후렴구 3개 이상 분석 권장 (Phase 5 검증 결과)"

    return AggregateResult(
        aggregate=aggregate,
        per_clip=per_clip,
        axis_stddev=axis_stddev,
        code_consensus=float(consensus),
        n_clips=n,
        reliability_tier=tier,
        reliability_desc=desc,
        aggregation_method=method,
    )


# ============================================================
# 7.6. 신인 캐스팅 평가 (v2 출시 트랙)
# ============================================================
#
# Phase 5 검증 통과 + Aggregate API 안정 후:
#   실전 신인 평가에는 단순 MBTI 분류 이상이 필요.
#   캐스팅 의사결정 (PRIORITY / PROMISING / HOLD / PASS) +
#   회사 헌법 OR 논리 outlier 식별 + 마마무/확장 거리 분리 + 권고 사항.
#
# 회사 헌법 정합:
#   - 종합 점수 산출 금지 → casting_tier는 분류 결과이지 점수 아님
#   - OR 논리 → 단일 축 강한 outlier만으로도 PRIORITY 가능
#   - 양쪽 꼬리 → Bright 끝 + Dark 끝, Subtle 끝 + Peak 끝 모두 가치
#   - 상위 0.05% → 단일 축 극단성으로 평가 (모든 축 합산 X)


@dataclass
class NewcomerEvaluation:
    """신인 보컬 캐스팅 평가 결과 (B2B 캐스팅 의사결정용)."""

    # 기반 분석
    aggregate_result: "AggregateResult"

    # 캐스팅 의사결정 (회사 헌법 정합)
    casting_tier: str             # PRIORITY / PROMISING / HOLD / PASS / MORE_DATA_NEEDED
    tier_summary: str             # 한 줄 요약
    tier_reasoning: List[str] = field(default_factory=list)  # 왜 이 tier인지 근거

    # OR 논리 outlier 진단 (회사 헌법)
    or_outlier_axes: List[Dict] = field(default_factory=list)
    # 예: [{"axis": "Style", "direction": "Peak", "extremeness": 0.45, "rare": True}, ...]

    # 마마무 / 확장 거리 분리 (golden 4 vs extended 5)
    distance_to_mamamoo: Dict[str, float] = field(default_factory=dict)
    distance_to_extended: Dict[str, float] = field(default_factory=dict)
    closest_mamamoo: str = ""
    closest_extended: str = ""
    closest_mamamoo_distance: float = 0.0
    differentiation_score: float = 0.0  # 0-1, 1=완전 새로운 영역

    # 권고 사항 + 리스크
    development_recommendations: List[str] = field(default_factory=list)
    risk_factors: List[str] = field(default_factory=list)

    # 비교 / 시각화용
    casting_id: str = ""          # 평가 ID (timestamp 기반)
    evaluator_version: str = "v2.5-phase5"


# 마마무 4인 vs 확장 5인 식별 (이미 PRIMARY_MEMBERS에 정의)
EXTENDED_VOCALISTS = {"태연", "아이유", "백예린", "권진아", "비비"}

# 회사 헌법: 단일 축이 0.5에서 얼마나 멀어졌으면 outlier?
OR_OUTLIER_THRESHOLD = 0.30   # axis 극단성 (|axis - 0.5|) 0.30 이상 = outlier
OR_OUTLIER_RARE = 0.40        # 0.40 이상 = 매우 희귀


def _evaluate_or_outliers(scores: AxisScores) -> List[Dict]:
    """4축 각각의 극단성 측정 — OR 논리 적용."""
    axes = [
        ("Brightness", scores.brightness, "Bright", "Dark"),
        ("Weight",     scores.weight,     "Dry",    "Warm"),
        ("Direction",  scores.direction,  "Outward", "Inward"),
        ("Style",      scores.style,      "Peak",    "Subtle"),
    ]
    outliers = []
    for name, val, high_name, low_name in axes:
        # 극단성: 0.5에서 얼마나 멀어졌는가
        extremeness = abs(val - 0.5)
        if extremeness >= OR_OUTLIER_THRESHOLD:
            direction = high_name if val >= 0.5 else low_name
            outliers.append({
                "axis": name,
                "value": round(val, 3),
                "direction": direction,
                "extremeness": round(extremeness, 3),
                "rare": extremeness >= OR_OUTLIER_RARE,
                "interpretation": _axis_interpretation(name, direction, extremeness),
            })
    return outliers


def _axis_interpretation(axis: str, direction: str, extremeness: float) -> str:
    """축×방향별 한 줄 해석."""
    extreme = "매우 강한" if extremeness >= OR_OUTLIER_RARE else "뚜렷한"
    mapping = {
        ("Brightness", "Bright"): f"{extreme} 청량·메탈릭 광택 — 후렴 폭발 잠재",
        ("Brightness", "Dark"):   f"{extreme} 흉성·묵직함 — 어두운 캐릭터 보이스 잠재",
        ("Weight", "Warm"):       f"{extreme} 비강 공명·따뜻함 — 감성 발라드 적합",
        ("Weight", "Dry"):        f"{extreme} 건조함·보이쉬 — 차별화된 텍스처",
        ("Direction", "Outward"): f"{extreme} 외향성·관객 압도 — 라이브 무대 강점",
        ("Direction", "Inward"):  f"{extreme} 내향성·끌어들이는 흡인력 — 친밀형 곡 적합",
        ("Style", "Peak"):        f"{extreme} 클라이맥스 구축력 — 후렴 임팩트",
        ("Style", "Subtle"):      f"{extreme} 정밀 빌드업 — 가벼운 성대·디테일 표현",
    }
    return mapping.get((axis, direction), f"{extreme} {axis} {direction} 특성")


def _compute_distance_breakdown(scores: AxisScores) -> Dict:
    """마마무 4인 / 확장 5인과의 거리 분리."""
    user_vec = np.array([scores.brightness, scores.weight, scores.direction, scores.style])
    mama_dist = {}
    ext_dist = {}
    for name, ref in MAMAMOO_REFERENCE.items():
        ref_vec = np.array([ref["brightness"], ref["weight"], ref["direction"], ref["style"]])
        d = float(np.linalg.norm(user_vec - ref_vec))
        if name in PRIMARY_MEMBERS:
            mama_dist[name] = d
        elif name in EXTENDED_VOCALISTS:
            ext_dist[name] = d
    closest_mama = min(mama_dist, key=mama_dist.get) if mama_dist else ""
    closest_ext = min(ext_dist, key=ext_dist.get) if ext_dist else ""
    closest_mama_d = mama_dist.get(closest_mama, 0.0)
    # 가장 가까운 마마무와의 거리 / 4축 공간 최대거리(2) → 차별성 점수
    differentiation = float(closest_mama_d / 2.0)
    return {
        "to_mamamoo": {k: round(v, 3) for k, v in mama_dist.items()},
        "to_extended": {k: round(v, 3) for k, v in ext_dist.items()},
        "closest_mamamoo": closest_mama,
        "closest_extended": closest_ext,
        "closest_mamamoo_distance": round(closest_mama_d, 3),
        "differentiation_score": round(differentiation, 3),
    }


def _determine_casting_tier(
    agg_result: "AggregateResult",
    or_outliers: List[Dict],
    distances: Dict,
) -> tuple:
    """캐스팅 tier 결정 — 회사 헌법 정합 (OR 논리, 종합 점수 X).

    Returns:
        (tier, summary, reasoning_list)
    """
    reasoning = []
    reliability = agg_result.reliability_tier
    uniqueness = agg_result.aggregate.uniqueness["score"]
    differentiation = distances["differentiation_score"]
    has_rare_outlier = any(o["rare"] for o in or_outliers)
    has_any_outlier = len(or_outliers) > 0
    n_outliers = len(or_outliers)

    # 1) 데이터 부족 → 판정 보류
    if reliability == "low":
        reasoning.append(f"단일 클립으로는 신뢰도 부족 (Phase 5 검증 결과)")
        reasoning.append("후렴구 3개 이상 수집 후 재평가 권장")
        return ("MORE_DATA_NEEDED", "데이터 부족 — 추가 클립 필요", reasoning)

    # 2) PRIORITY 조건 — OR 논리 (단일 축이라도 강하면 충분)
    if has_rare_outlier and reliability in ("high", "very_high"):
        rare_axes = [o["axis"] for o in or_outliers if o["rare"]]
        reasoning.append(f"매우 희귀한 단일축 outlier 발견 ({', '.join(rare_axes)})")
        reasoning.append(f"신뢰도 {reliability} — 평가 견고")
        reasoning.append("회사 헌법 OR 논리: 단일 차원 극단치만으로 PRIORITY")
        return ("PRIORITY", "회사 헌법 OR 논리에 따른 최우선 발굴", reasoning)

    if uniqueness >= 75 and reliability in ("high", "very_high"):
        reasoning.append(f"고유성 {uniqueness:.0f} — 기존 가수 영역과 명확히 구별")
        reasoning.append(f"가장 가까운 마마무({distances['closest_mamamoo']})와도 {differentiation*100:.0f}% 차이")
        return ("PRIORITY", "기존 K-POP 가수와 차별되는 새 영역", reasoning)

    # 3) PROMISING — 단일 축 outlier 또는 중간 고유성
    if has_any_outlier:
        outlier_axes = [o["axis"] + "(" + o["direction"] + ")" for o in or_outliers]
        reasoning.append(f"단일축 outlier {n_outliers}개 발견 — {', '.join(outlier_axes)}")
        reasoning.append("OR 논리에 따라 잠재력 인정")
        if reliability == "medium":
            reasoning.append("신뢰도 medium — 클립 추가 시 PRIORITY 가능")
        return ("PROMISING", f"단일축 outlier 보유 — 추가 검토 가치", reasoning)

    if uniqueness >= 50:
        reasoning.append(f"고유성 {uniqueness:.0f} — 기존과 차별 가능")
        return ("PROMISING", "차별 가능성 보유 — 발전 잠재", reasoning)

    # 4) HOLD — 차별점 있으나 약함
    if uniqueness >= 35:
        reasoning.append(f"고유성 {uniqueness:.0f} — 평균 이상이나 차별점 약함")
        reasoning.append("발전 방향 명확화 후 재평가 가치")
        return ("HOLD", "약한 차별점 — 발전 방향 모색 필요", reasoning)

    # 5) PASS — 기존과 유사 영역
    reasoning.append(f"고유성 {uniqueness:.0f} — 기존 가수 영역에 흡수됨")
    reasoning.append(f"가장 가까운: {distances['closest_mamamoo']} (마마무) / {distances['closest_extended']} (확장)")
    reasoning.append("OR 논리상으로도 outlier 부재")
    return ("PASS", "기존 K-POP 가수와 유사 — 차별화 어려움", reasoning)


def _generate_recommendations(
    agg_result: "AggregateResult",
    or_outliers: List[Dict],
    distances: Dict,
    tier: str,
) -> tuple:
    """개발 권고 + 리스크 산출."""
    recs = []
    risks = []
    scores = agg_result.aggregate.axis_scores
    uniqueness = agg_result.aggregate.uniqueness["score"]
    closest_mama = distances["closest_mamamoo"]

    # tier별 권고
    if tier == "PRIORITY":
        for o in or_outliers:
            if o["rare"]:
                recs.append(f"강점 강화: {o['axis']} {o['direction']} ({o['interpretation']})")
        recs.append("RBW 트랙과 협업 영역 검토 — 차별 색깔 보존 우선")
    elif tier == "PROMISING":
        for o in or_outliers:
            recs.append(f"발전 축: {o['axis']} {o['direction']} 방향 — {o['interpretation']}")
        recs.append("후렴구 3개 + 발라드/업템포 다양화 클립으로 재평가")
    elif tier == "HOLD":
        # 가장 약한 축 식별
        ax_dists = {
            "Brightness": abs(scores.brightness - 0.5),
            "Weight":     abs(scores.weight - 0.5),
            "Direction":  abs(scores.direction - 0.5),
            "Style":      abs(scores.style - 0.5),
        }
        weakest = min(ax_dists, key=ax_dists.get)
        recs.append(f"가장 약한 축({weakest}, 중립 0.5 근처) — 캐릭터 명확화 필요")
        recs.append(f"비교 대상: {closest_mama} — 그와 어떻게 다를지 의식적 차별화")
    elif tier == "PASS":
        recs.append(f"현 상태 — {closest_mama} 영역과 유사. 캐스팅 시 차별점 부재")
        recs.append("재평가 시점: 6개월 후 또는 음역대/장르 확장 후")
    elif tier == "MORE_DATA_NEEDED":
        recs.append("후렴구 3개 이상 수집 — 다양한 곡/감정에서 녹음")
        recs.append("최소 클립 30초 이상 권장")

    # 리스크 식별
    if agg_result.code_consensus < 0.5 and agg_result.n_clips > 1:
        risks.append(f"클립별 코드 불일치 {(1 - agg_result.code_consensus)*100:.0f}% — 보컬 가변성 큼")
    max_std = max(agg_result.axis_stddev.values()) if agg_result.axis_stddev else 0
    if max_std > 0.20:
        risks.append(f"4축 표준편차 σ={max_std:.2f} — 일관성 부족, 컨디션 의존 가능")
    if uniqueness < 40 and tier in ("HOLD", "PASS"):
        risks.append(f"고유성 {uniqueness:.0f} — 기존 가수 모방 위험")
    # 마마무 거리 너무 가까우면 - 화사·솔라 등 직접 비교 위험
    closest_d = distances["closest_mamamoo_distance"]
    if closest_d < 0.15 and tier != "MORE_DATA_NEEDED":
        risks.append(f"{closest_mama}와 거리 {closest_d:.2f} — 직접 비교 위험 (카피 인상)")

    return recs, risks


def evaluate_newcomer(
    measurements_list: List[Dict],
    candidate_id: str = "",
    method: str = "axis_mean",
) -> NewcomerEvaluation:
    """신인 보컬 캐스팅 평가 — 회사 헌법 정합 (B2B 의사결정용).

    Phase 5 검증된 aggregate 분석 + 캐스팅 tier 결정 + 회사 헌법 OR 논리 +
    개발 권고 + 리스크 식별.

    Args:
        measurements_list: 후보자의 N개 클립 measurements (1개 이상)
        candidate_id: 평가 ID (옵션, 자동 timestamp 생성)
        method: aggregate 방식 ("axis_mean" 권장)

    Returns:
        NewcomerEvaluation — 캐스팅 의사결정 + 권고

    Example:
        >>> meas_list = [extract_measurements(p) for p in candidate_clip_paths]
        >>> eval_result = evaluate_newcomer(meas_list, candidate_id="C-001")
        >>> print(eval_result.casting_tier, eval_result.tier_summary)
        PROMISING 단일축 outlier 보유 — 추가 검토 가치
    """
    import time as _t

    # 1. Aggregate 분석 (Phase 5 검증된 방식)
    agg = analyze_member_aggregate(measurements_list, method=method)

    # 2. OR 논리 outlier 진단 (회사 헌법)
    or_outliers = _evaluate_or_outliers(agg.aggregate.axis_scores)

    # 3. 거리 분리 (마마무 vs 확장)
    distances = _compute_distance_breakdown(agg.aggregate.axis_scores)

    # 4. 캐스팅 tier 결정
    tier, summary, reasoning = _determine_casting_tier(agg, or_outliers, distances)

    # 5. 권고 + 리스크
    recs, risks = _generate_recommendations(agg, or_outliers, distances, tier)

    return NewcomerEvaluation(
        aggregate_result=agg,
        casting_tier=tier,
        tier_summary=summary,
        tier_reasoning=reasoning,
        or_outlier_axes=or_outliers,
        distance_to_mamamoo=distances["to_mamamoo"],
        distance_to_extended=distances["to_extended"],
        closest_mamamoo=distances["closest_mamamoo"],
        closest_extended=distances["closest_extended"],
        closest_mamamoo_distance=distances["closest_mamamoo_distance"],
        differentiation_score=distances["differentiation_score"],
        development_recommendations=recs,
        risk_factors=risks,
        casting_id=candidate_id or _t.strftime("EVAL-%Y%m%d-%H%M%S"),
    )


# ============================================================
# 8. CLI / 빠른 테스트
# ============================================================

if __name__ == "__main__":
    # 휘인 기준값으로 자가 테스트
    sample_measurements = {
        "spectral_centroid_hz": 2200,
        "chest_voice_ratio": 0.25,
        "formant_1_hz": 700,
        "formant_2_hz": 1900,
        "nasal_resonance_ratio": 0.65,
        "breathiness": 0.55,
        "hnr_db": 18,
        "dynamic_range_db": 15,
        "attack_sharpness": 0.30,
        "loudness_smoothness": 0.85,
        "climax_building": 0.25,
        "energy_change_rate": 0.20,
    }

    result = analyze_vocal_mbti(sample_measurements)

    print("=" * 60)
    print(f"보컬 MBTI 결과 (휘인 시뮬레이션)")
    print("=" * 60)
    print(f"4축 점수:")
    print(f"  Brightness: {result.axis_scores.brightness:.2f}")
    print(f"  Weight:     {result.axis_scores.weight:.2f}")
    print(f"  Direction:  {result.axis_scores.direction:.2f}")
    print(f"  Style:      {result.axis_scores.style:.2f}")
    print(f"\n코드: {result.code}-{int(result.type_percentile)}")
    print(f"설명: {result.code_description}")
    print(f"\n5프레임 메시지:")
    print(f"  [1] {result.frame_1_attention}")
    print(f"  [2] {result.frame_2_code_intro}")
    print(f"  [3] {result.frame_3_rarity}")
    print(f"  [4] {result.frame_4_celeb}")
    print(f"  [5] {result.frame_5_emotional}")
    print(f"\n셀럽 매칭 TOP 3:")
    for m in result.celeb_matches[:3]:
        print(f"  {m.name} ({m.code}): {m.similarity_percent:.1f}%")
