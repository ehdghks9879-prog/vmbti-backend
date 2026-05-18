FROM python:3.11-slim

WORKDIR /code

# 시스템 의존성 — 오디오 처리 (libsndfile + ffmpeg)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libsndfile1 \
    ffmpeg \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# HF Spaces 권한 처리 — non-root user
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"
ENV HOME=/home/user
ENV PORT=7860

WORKDIR /home/user/app

# Python 의존성 먼저 설치 (Docker 캐시 활용)
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip
RUN pip install --no-cache-dir -r requirements.txt

# 앱 코드 복사
COPY --chown=user . .

# 포트 7860 — HF Spaces 기본
EXPOSE 7860

# FastAPI 실행 (uvicorn)
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
