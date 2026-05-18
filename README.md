---
title: VOCAL MBTI Backend
emoji: 🎤
colorFrom: green
colorTo: purple
sdk: docker
app_port: 7860
pinned: true
license: apache-2.0
short_description: 璞玉문화 v2 보컬 MBTI FastAPI 백엔드 (WeChat 미니프로그램 + PWA 공용)
---

# 🎤 VOCAL MBTI Backend

璞玉문화 v2 통합 보컬 MBTI 시스템 — **FastAPI 백엔드** (위챗 미니프로그램 + 모바일 PWA 공통).

## 🎯 제공 엔드포인트

| Method | Path | 용도 |
|---|---|---|
| GET  | `/api/health`             | 헬스 체크 + 회사 헌법 확인 |
| GET  | `/api/types`              | 16타입 + 9인 보컬리스트 사전 |
| POST | `/api/analyze`            | 단일 오디오 분석 (동기) |
| POST | `/api/analyze_aggregate`  | 다중 클립 aggregate 분석 |
| POST | `/api/analyze_url`        | YouTube URL 분석 (동기) |
| POST | `/api/analyze_url_async`  | **URL 비동기 (긴 음원, timeout 없음)** |
| POST | `/api/analyze_async`      | **파일 비동기** |
| GET  | `/api/jobs/{id}`          | 비동기 job 상태 조회 (2초 폴링 권장) |
| POST | `/api/evaluate_newcomer`  | 신인 캐스팅 평가 (B2B) |

## 🛡 회사 헌법 준수

- 종합 점수 산출 영구 금지 — 4축 분리 + 코드 + 백분위
- OR 논리 — 단일 차원 outlier만으로도 가치
- 양쪽 꼬리 — Bright 끝 + Dark 끝 모두 추적
- 상위 0.05% — 단일 축 극단성으로 평가

## 📊 정합성 검증 (Phase 5)

RBW 제공 마마무 4인 stems 38개로 검증 완료:
- 멤버-aggregate 코드 일치 4/4 (100%)
- 본인 top1 매칭 4/4 (100%)

## 🧬 백엔드 모드

| 모드 | 조건 | 정확도 |
|---|---|---|
| `extractor` | audio_extractor_pro + parselmouth + crepe 등 | 정식 (Phase 5 검증) |
| `librosa` | librosa만 | 1차 모델 (Phase 5와 거의 동등) |
| `simulated` | 둘 다 미가용 | 데모 (UI 검증용) |

HF Space의 이 배포는 **librosa 모드** 기본. 추후 정식 추출기 추가 가능.

## 🚀 호출 예시

```bash
curl https://yourname-vocal-mbti-backend.hf.space/api/health
```

응답:
```json
{
  "ok": true,
  "version": "1.0.0-mvp",
  "backend_mode": "librosa",
  "constitution": {
    "no_composite_score": true,
    "or_logic": true,
    "both_tails": true,
    "outlier_threshold_pct": 0.05
  }
}
```

비동기 URL 분석:
```bash
# Submit job
curl -X POST "https://...hf.space/api/analyze_url_async" \
     -d "url=https://www.youtube.com/watch?v=..."
# → {"job_id": "abc123", "status": "queued"}

# Poll
curl https://...hf.space/api/jobs/abc123
# → {"status": "analyzing", "progress": 70, ...}
# → {"status": "done", "result": {...}}
```

## 📦 의존성

`requirements.txt` — slim, librosa 기반. 풀 audio_extractor_pro는 추후 추가.

## 🔗 클라이언트

- **WeChat Mini Program**: `wechat/` 폴더 (이 repo 또는 별도 repo)
- **PWA**: `mobile_app/` 폴더

작성일: 2026-05-18
