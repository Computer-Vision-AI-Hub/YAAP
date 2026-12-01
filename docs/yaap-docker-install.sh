#!/bin/bash
# YAAP install from Docker Hub — GPU or CPU.
#
#   curl -O https://computer-vision-ai-hub.github.io/YAAP/yaap-docker-install.sh
#   bash yaap-docker-install.sh gpu        (or: cpu)
#
# Checks Docker, for gpu, the NVIDIA Container Toolkit, pulls computervisionaihub/yaap:<gpu|cpu>, then hands
# over to the portable launcher that ships inside the image: it writes ~/YAAP/docker-compose.yml, installs the YAAP
# icon (app menu + Desktop; right-click → Stop YAAP), starts YAAP and opens the browser.
set -e

MODE="$1"
case "$MODE" in
  gpu|cpu) ;;
  *) echo "Usage: bash yaap-docker-install.sh gpu|cpu"; exit 1 ;;
esac
IMAGE="${YAAP_IMAGE:-computervisionaihub/yaap:$MODE}"
YAAP_HOME="${YAAP_HOME:-$HOME/YAAP}"

command -v docker >/dev/null 2>&1 || { echo "Docker is not installed — https://docs.docker.com/engine/install/"; exit 1; }
if [ "$MODE" = gpu ] && ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
  echo "Docker can't use the GPU (NVIDIA Container Toolkit missing). Install it with:"
  echo "  sudo apt install nvidia-container-toolkit"
  echo "  sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker"
  echo "…or install the CPU version: bash yaap-docker-install.sh cpu"
  exit 1
fi

if docker image inspect "$IMAGE" >/dev/null 2>&1 && [ "${YAAP_PULL:-0}" != "1" ]; then
  echo "[yaap] using $IMAGE (YAAP_PULL=1 to fetch the newest)"
else
  echo "[yaap] pulling $IMAGE (several GB)…"
  docker pull "$IMAGE"
fi

mkdir -p "$YAAP_HOME"
docker run --rm --entrypoint cat "$IMAGE" /opt/yaap-portable-launch.sh > "$YAAP_HOME/yaap-launch.sh"
chmod +x "$YAAP_HOME/yaap-launch.sh"
YAAP_MODE="$MODE" YAAP_IMAGE="$IMAGE" YAAP_HOME="$YAAP_HOME" exec bash "$YAAP_HOME/yaap-launch.sh"
