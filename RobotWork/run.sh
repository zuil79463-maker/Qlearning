#!/usr/bin/env bash
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin="$project_dir/.venv/bin/python"
if [[ ! -x "$python_bin" ]]; then
    printf 'First create the environment: %s/setup_env.sh\n' "$project_dir" >&2
    exit 1
fi

cd "$project_dir"
export PYGAME_HIDE_SUPPORT_PROMPT=1
export PYTHONDONTWRITEBYTECODE=1
exec "$python_bin" "$project_dir/train.py" "$@"
