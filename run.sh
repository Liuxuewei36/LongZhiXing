#!/usr/bin/env sh
# Backward-compatible launcher.
set -eu
exec "$(dirname -- "$0")/run_app.sh" "$@"
