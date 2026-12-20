#!/usr/bin/env bash
# Create a Linux environment without changing system Python or ROS packages.
set -euo pipefail

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${ROBOTWORK_PYTHON:-/usr/bin/python3}
venv_dir="$project_dir/.venv"

"$python_bin" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ is required"'
if [[ -f "$venv_dir/pyvenv.cfg" && ! -x "$venv_dir/bin/python" ]]; then
    printf 'The existing .venv is not a Linux environment. Move it aside before running this installer.\n' >&2
    exit 1
fi
if [[ ! -x "$venv_dir/bin/python" ]]; then
    if ! "$python_bin" -m venv "$venv_dir"; then
        printf 'Install Ubuntu venv support with: sudo apt-get install python3-venv\n' >&2
        exit 1
    fi
fi

# Override this for another mirror; this setting applies only to this script.
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}
"$venv_dir/bin/python" -m pip install --disable-pip-version-check --upgrade pip
"$venv_dir/bin/python" -m pip install --disable-pip-version-check -r "$project_dir/requirements.txt"
"$venv_dir/bin/python" -m pip check
printf '\nEnvironment ready. Start with: %s/run.sh\n' "$project_dir"
