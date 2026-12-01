# ─────────────────────────────────────────────────────────────────────
# YAAP — Yet Another Annotation Platform
#
# Two build targets:
#   gpu (default)  docker build -t yaap .          ← last stage wins
#   cpu            docker build -t yaap:cpu --target cpu .
#
# All state (images, labels, models, runs, DB) is bind-mounted at /app/data,
# so nothing ever leaves the host. See docker-compose.yml.
# ─────────────────────────────────────────────────────────────────────

# ── CPU image ────────────────────────────────────────────────────────
FROM python:3.11-slim AS cpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/app/data/models \
    MPLCONFIGDIR=/tmp/mpl \
    HOME=/home/yaap

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 openssh-client rsync git && \
    rm -rf /var/lib/apt/lists/*

# Non-root user — UID/GID default to 1000.
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} yaap && useradd -m -u ${UID} -g ${GID} -s /bin/sh yaap

WORKDIR /app
# CPU-only torch.
RUN pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY run.py entrypoint.sh start.sh ./
COPY docs/yaap-portable-launch.sh /opt/yaap-portable-launch.sh
RUN chmod +x entrypoint.sh start.sh && chown -R yaap:yaap /app

EXPOSE 8811 8812
VOLUME ["/app/data"]
CMD ["./entrypoint.sh"]

# ── GPU image (NVIDIA) — default build target ──────────────
FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04 AS gpu

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEBIAN_FRONTEND=noninteractive \
    YOLO_CONFIG_DIR=/app/data/models \
    MPLCONFIGDIR=/tmp/mpl \
    HOME=/home/yaap

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3-pip python3.11-venv \
        libgl1 libglib2.0-0 openssh-client rsync git && \
    rm -rf /var/lib/apt/lists/* && \
    ln -sf /usr/bin/python3.11 /usr/local/bin/python && \
    ln -sf /usr/bin/pip3 /usr/local/bin/pip

# Non-root user — UID/GID default to 1000 
ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} yaap && useradd -m -u ${UID} -g ${GID} -s /bin/sh yaap

WORKDIR /app
# CUDA 12.4 torch wheels 
RUN python -m pip install -U pip setuptools wheel && \
    pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
COPY requirements.txt ./
RUN pip install -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
COPY run.py entrypoint.sh start.sh ./

COPY docs/yaap-portable-launch.sh /opt/yaap-portable-launch.sh
RUN chmod +x entrypoint.sh start.sh && chown -R yaap:yaap /app

EXPOSE 8811 8812
VOLUME ["/app/data"]
CMD ["./entrypoint.sh"]

