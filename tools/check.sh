#!/bin/sh
# Everything that must pass before a change is done. Stops at the first failure.
#   tools/check.sh              lint, frontend scripts, doc counts, backend tests (in Docker), frontend tests
#   tools/check.sh --no-docker  run the backend tests with the local Python instead (needs requirements*.txt installed);
#                               also the default when there is no local Dockerfile.test
set -e
cd "$(dirname "$0")/.."

# the test image (local Dockerfile.test) = the GPU image + pytest, httpx, ruff — built once when missing (the current code is mounted over it)
[ -f Dockerfile.test ] || set -- --no-docker
docker_test() { docker image inspect yaap:test >/dev/null 2>&1 || docker build -f Dockerfile.test -t yaap:test .; }
echo "== ruff"
if command -v ruff >/dev/null 2>&1 || [ "$1" = "--no-docker" ]; then ruff check .
else docker_test && docker run --rm -u "$(id -u):$(id -g)" -v "$PWD:/app" -w /app --entrypoint python yaap:test -m ruff check . --no-cache; fi
echo "== frontend scripts"; python3 tools/check_js.py
echo "== doc counts";      python3 tools/doc_counts.py --check
echo "== backend tests"
if [ "$1" = "--no-docker" ]; then
  python3 -m pytest tests -q -p no:cacheprovider -W ignore
else
  docker_test
  docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD/backend:/app/backend:ro" -v "$PWD/tests:/app/tests:ro" \
    -v "$PWD/frontend:/app/frontend:ro" -w /app --entrypoint python yaap:test -m pytest tests -q -p no:cacheprovider -W ignore
fi
echo "== frontend tests";  python3 tests/frontend/run.py
echo "all checks passed"
