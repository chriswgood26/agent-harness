#!/usr/bin/env bash
# Offline gate: no em-dashes in repo files, then the full test suite with warnings as errors.
# No API key needed; every test runs against FakeClient.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"

# evals/data holds real vault data and traces/ holds run output; neither is repo content.
# Pruned by path, so a directory that merely shares a name (a nested data/ or traces/) is still scanned.
hits="$(find . \( -path ./.git -o -path ./.superpowers -o -path ./evals/data -o -path ./traces \) -prune -o -type f -exec grep -l $'\xe2\x80\x94' {} + || true)"
if [ -n "$hits" ]; then
  echo "em-dash found in:" >&2
  echo "$hits" >&2
  exit 1
fi

"$HOME/.venvs/agent-harness/bin/python" -m pytest -q -W error

echo "CHECK OK"
