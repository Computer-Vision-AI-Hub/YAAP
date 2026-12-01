#!/bin/sh
# Start YAAP with team mode: members on your network annotate from their browsers using main's resources.
#   ./yaap-team.sh            GPU image
#   ./yaap-team.sh cpu        CPU image
# Port 8812 is opened to the local network; nobody gets in until main switches hosting on (Team → Members)
# and gives them a key.
# Port 8811 stays on main computer only.
set -e
cd "$(dirname "$0")"
ADDRS=$(hostname -I 2>/dev/null | tr ' ' '\n' | grep -E '^(10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)' | grep -v '^172\.1[7-9]\.' | paste -sd, -)
export YAAP_TEAM=1 YAAP_TEAM_BIND=0.0.0.0 YAAP_HOST_ADDRS="${YAAP_HOST_ADDRS:-$ADDRS}"
echo "Team mode on. This computer's address(es): ${YAAP_HOST_ADDRS:-not detected — enter it on the Team page}"
echo "If a firewall is running, allow the port:  sudo ufw allow 8812/tcp"
if [ "$1" = "cpu" ]; then exec docker compose --profile cpu up -d yaap-cpu; fi
exec docker compose up -d
