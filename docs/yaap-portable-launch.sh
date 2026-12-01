#!/bin/bash
# YAAP portable launcher.
# Pulls the published computervisionaihub/yaap image (GPU or CPU, detected), writes ~/YAAP/docker-compose.yml,
# installs a desktop shortcut the first time it runs, starts YAAP and opens the browser.
#
# Get it:  docker run --rm computervisionaihub/yaap:cpu cat /opt/yaap-portable-launch.sh > yaap-portable-launch.sh
#     or:  curl -O https://computer-vision-ai-hub.github.io/YAAP/yaap-portable-launch.sh
# Run it:  bash yaap-portable-launch.sh        (from then on: the YAAP icon)
#
# Options (environment variables):
#   YAAP_MODE=cpu|gpu        force CPU or GPU instead of detecting
#   YAAP_IDLE_SHUTDOWN=0     keep YAAP running after the tab closes (stop: right-click the icon → Stop YAAP)
#   YAAP_MCP=1               let AI agents connect (MCP at http://127.0.0.1:8811/mcp)
#   YAAP_TEAM=1              team mode: members on your network annotate from their browsers (port 8812, LAN)
#   YAAP_IMAGE=<image:tag>   use another image (default computervisionaihub/yaap:gpu or :cpu)
#   YAAP_PORT=8811           another port on this computer, if 8811 is taken (first run, or with a template change)
#   YAAP_NO_BROWSER=1        don't open the browser (scripts, tests)
#   YAAP_HOME=~/YAAP         where data, models and the compose file live
set -e

TEMPLATE_VERSION=4            # bump when the compose file below changes: existing installs regenerate it

YAAP_HOME="${YAAP_HOME:-$HOME/YAAP}"
PORT="${YAAP_PORT:-8811}"
SELF="$YAAP_HOME/yaap-launch.sh"
COMPOSE_FILE="$YAAP_HOME/docker-compose.yml"
STAMP_FILE="$YAAP_HOME/.compose-stamp"
WATCHER="$YAAP_HOME/watch-idle.sh"
LOG_FILE="$YAAP_HOME/.launch.log"
URL="http://127.0.0.1:$PORT"

# Double-clicking a .desktop icon gives a bare-bones environment: make sure docker / nvidia-smi are on PATH.
export PATH="$PATH:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin"

mkdir -p "$YAAP_HOME/data/models" "$YAAP_HOME/seg_models"
chmod -R a+rwX "$YAAP_HOME/data" "$YAAP_HOME/seg_models" 2>/dev/null || true   # the container user writes here

exec > >(tee -a "$LOG_FILE") 2>&1
echo "── $(date) ──"
notify() { command -v notify-send >/dev/null 2>&1 && notify-send "YAAP" "$1" 2>/dev/null || true; }
trap 'notify "Failed to start — see '"$LOG_FILE"' for details"' ERR

if ! command -v docker >/dev/null 2>&1; then
  echo "[yaap] Docker is not installed or not on PATH."
  notify "Docker not found — install Docker first."
  exit 1
fi

# Keep a copy of this launcher in YAAP_HOME, so the desktop shortcut always finds it.
if [ "$(readlink -f "$0")" != "$(readlink -f "$SELF" 2>/dev/null || echo "")" ]; then
  cp "$0" "$SELF"
  chmod +x "$SELF"
fi

detect_mode() {
  if [ "$YAAP_MODE" = "cpu" ] || [ "$YAAP_MODE" = "gpu" ]; then
    echo "$YAAP_MODE"; return
  fi
  if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
    echo cpu; return
  fi
  if docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q nvidia; then
    echo gpu
  else
    echo "[yaap] NVIDIA GPU found, but Docker can't use it — install the NVIDIA Container Toolkit:" >&2
    echo "        sudo apt install nvidia-container-toolkit" >&2
    echo "        sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker" >&2
    notify "GPU found but Docker can't use it — running on CPU. See $LOG_FILE."
    echo cpu
  fi
}

write_compose() {
  local mode="$1" image="${YAAP_IMAGE:-computervisionaihub/yaap:$1}" gpu="" preload
  if [ "$mode" = "gpu" ]; then
    # sam3 = SAM 3 · yolo26n = what ultralytics' AMP check loads before GPU training · -seg / -cls = Bootstrap's defaults
    preload="sam3.pt yolo11n.pt yolo26n.pt yolo11n-seg.pt yolo11n-cls.pt"
    gpu='    shm_size: "8gb"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]'
  else
    preload="sam3.pt yolo11n.pt yolo11n-seg.pt yolo11n-cls.pt"
  fi
  # \${…} stays literal: docker compose reads YAAP_MCP / YAAP_TEAM / … from the environment at every start
  cat > "$COMPOSE_FILE" << EOF
# Written by yaap-launch.sh (template v$TEMPLATE_VERSION, $mode). Edits are kept until the template version changes;
# the previous file is then saved as docker-compose.yml.bak.
services:
  yaap:
    image: $image
    container_name: yaap
    ports:
      - "127.0.0.1:$PORT:8811"
      - "\${YAAP_TEAM_BIND:-127.0.0.1}:8812:8812"   # team mode: members' app (LAN only when YAAP_TEAM=1)
    volumes:
      - $YAAP_HOME/data:/app/data
      - $YAAP_HOME/seg_models:/app/seg_models
    restart: unless-stopped
    environment:
      PRELOAD_MODELS: "$preload"     # downloaded once at first start, then YAAP runs offline
      YAAP_MCP: \${YAAP_MCP:-0}
      YAAP_MCP_TOKEN: \${YAAP_MCP_TOKEN:-}
      YAAP_TEAM: \${YAAP_TEAM:-0}
      YAAP_HOST_ADDRS: \${YAAP_HOST_ADDRS:-}
$gpu
EOF
  echo "$mode v$TEMPLATE_VERSION" > "$STAMP_FILE"
  echo "[yaap] wrote $COMPOSE_FILE ($mode, $image)"
}

MODE=$(detect_mode)
echo "[yaap] mode: $MODE"
HAVE_STAMP=$(cat "$STAMP_FILE" 2>/dev/null || echo "")
if [ ! -f "$COMPOSE_FILE" ] || [ "$HAVE_STAMP" != "$MODE v$TEMPLATE_VERSION" ]; then
  [ -f "$COMPOSE_FILE" ] && cp "$COMPOSE_FILE" "$COMPOSE_FILE.bak"
  write_compose "$MODE"
fi

# A container named "yaap" that this launcher doesn't manage: an old install (made with `docker create`)
# is replaced — its data lives in YAAP_HOME too; one from a repo checkout is left alone.
if docker container inspect yaap >/dev/null 2>&1; then
  owner=$(docker inspect -f '{{index .Config.Labels "com.docker.compose.project.working_dir"}}' yaap 2>/dev/null || true)
  if [ -z "$owner" ]; then
    echo "[yaap] replacing an old yaap container (made without compose); data in $YAAP_HOME is kept"
    docker rm -f yaap >/dev/null
  elif [ "$(readlink -f "$owner")" != "$(readlink -f "$YAAP_HOME")" ]; then
    echo "[yaap] another YAAP is installed from $owner — stop it there first (cd $owner && docker compose down)."
    notify "Another YAAP ($owner) is using the name 'yaap' — stop it first."
    exit 1
  fi
fi

# Idle-shutdown watcher: stops YAAP once the last tab has been closed for GRACE seconds and nothing used it since.
cat > "$WATCHER.tmp" << 'EOF'
#!/bin/bash
export PATH="$PATH:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/snap/bin"
cd "$(dirname "$0")"
GRACE=120
MARKER="data/.leave_at"
log() { echo "[watcher $(date '+%F %T')] $*" >> .launch.log; }
while true; do
  sleep 15
  if ! docker compose ps --status running --quiet 2>/dev/null | grep -q .; then
    exit 0                       # stopped some other way
  fi
  [ -f "$MARKER" ] || continue   # YAAP writes it when the last tab closes and no job or agent is busy
  left_at=$(cat "$MARKER" 2>/dev/null || echo 0)
  case "$left_at" in ''|*[!0-9]*) rm -f "$MARKER"; continue ;; esac
  [ $(( $(date +%s) - left_at )) -ge "$GRACE" ] || continue
  # any real request after the "leaving" signal means the page is still in use
  if docker logs --since "$left_at" yaap 2>&1 | grep -E '"(GET|POST|PUT|PATCH|DELETE) ' \
      | grep -v -E '/api/system/(leaving|here)' | grep -q .; then
    log "activity after the tab closed — staying up"
    rm -f "$MARKER"
    continue
  fi
  log "no YAAP tab for ${GRACE}s — stopping YAAP"
  docker compose down
  rm -f "$MARKER"
  exit 0
done
EOF
chmod +x "$WATCHER.tmp"
mv -f "$WATCHER.tmp" "$WATCHER"

# Desktop shortcut (app menu + Desktop), rewritten every time so older installs get the current one.
APPS="$HOME/.local/share/applications"
DESKTOP_FILE="$APPS/yaap.desktop"
LOGO="$YAAP_HOME/yaap-logo.png"
mkdir -p "$APPS"
if [ ! -s "$LOGO" ]; then
  docker run --rm --entrypoint cat "${YAAP_IMAGE:-computervisionaihub/yaap:$MODE}" /app/frontend/img/yaap-logo.png > "$LOGO" 2>/dev/null \
    || curl -fsSL -m 20 https://computer-vision-ai-hub.github.io/YAAP/img/yaap-logo.png -o "$LOGO" 2>/dev/null || true
  [ -s "$LOGO" ] || rm -f "$LOGO"
fi
ICON="applications-graphics"
[ -s "$LOGO" ] && ICON="$LOGO"
cat > "$DESKTOP_FILE" << EOF
[Desktop Entry]
Type=Application
Name=YAAP
Comment=Yet Another Annotation Platform
Exec=bash -lc "$SELF"
Icon=$ICON
Terminal=false
Categories=Graphics;
Actions=team;stop;

[Desktop Action team]
Name=Start with team mode
Exec=bash -lc "YAAP_TEAM=1 '$SELF'"

[Desktop Action stop]
Name=Stop YAAP
Exec=bash -lc "cd '$YAAP_HOME' && docker compose down"
EOF
DESKTOP_DIR=$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")
if [ -d "$DESKTOP_DIR" ]; then
  cp "$DESKTOP_FILE" "$DESKTOP_DIR/yaap.desktop"
  chmod +x "$DESKTOP_DIR/yaap.desktop"
  command -v gio >/dev/null 2>&1 && gio set "$DESKTOP_DIR/yaap.desktop" "metadata::trusted" true 2>/dev/null || true
fi
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" 2>/dev/null || true

notify "Starting… the first run downloads the image and models (several GB)."
cd "$YAAP_HOME"
# team mode: open the members' port (8812) to the LAN and pass this computer's addresses (as yaap-team.sh does)
if [ "${YAAP_TEAM:-0}" = "1" ]; then
  ADDRS=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)' | grep -v '^172\.1[7-9]\.' | paste -sd, -)
  export YAAP_TEAM_BIND=0.0.0.0 YAAP_HOST_ADDRS="${YAAP_HOST_ADDRS:-$ADDRS}"
  echo "[yaap] team mode on — this computer's address(es): ${YAAP_HOST_ADDRS:-not detected, enter it on the Team page}"
fi
# compose recreates the container by itself when the file or the image changed
if ! docker compose up -d; then
  if [ "$MODE" = "gpu" ] && [ -z "$YAAP_MODE" ]; then
    echo "[yaap] GPU start failed — falling back to CPU."
    notify "GPU start failed — falling back to CPU. See $LOG_FILE."
    cp "$COMPOSE_FILE" "$COMPOSE_FILE.bak"
    MODE=cpu
    write_compose cpu
    docker compose up -d
  else
    false   # → the ERR trap
  fi
fi
rm -f data/.leave_at

if [ "$MODE" = "gpu" ]; then
  docker exec yaap nvidia-smi -L 2>/dev/null && echo "[yaap] GPU visible inside the container." \
    || echo "[yaap] WARNING: GPU not visible inside the container."
fi

echo "Waiting for YAAP…"
for _ in $(seq 1 900); do
  curl -s -o /dev/null -w "%{http_code}" "$URL/" 2>/dev/null | grep -q 200 && break
  if ! docker compose ps --status running --quiet 2>/dev/null | grep -q .; then
    echo "[yaap] the container stopped — last log lines:"
    docker compose logs --tail 40
    false
  fi
  sleep 1
done

# One watcher: replace an older one (also after a reboot, when Docker restarted YAAP without it).
OLD_PID=$(cat "$YAAP_HOME/.watcher.pid" 2>/dev/null || echo "")
[ -n "$OLD_PID" ] && kill "$OLD_PID" 2>/dev/null || true
rm -f "$YAAP_HOME/.watcher.pid"
if [ "${YAAP_IDLE_SHUTDOWN:-1}" != "0" ]; then
  nohup "$WATCHER" >/dev/null 2>&1 &
  echo $! > "$YAAP_HOME/.watcher.pid"
else
  echo "[yaap] idle shutdown off — stop with: right-click the YAAP icon → Stop YAAP"
fi

notify "Ready ($MODE) — opening YAAP in your browser."
[ "${YAAP_NO_BROWSER:-0}" = "1" ] && { echo "YAAP is up — $URL"; exit 0; }
xdg-open "$URL" 2>/dev/null || open "$URL" 2>/dev/null || echo "YAAP is up — open $URL in your browser."
