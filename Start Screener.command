#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
  echo "Python environment missing. Follow Quick start in README.md."
  exit 1
fi
exec .venv/bin/python -m app.screener "$@"
