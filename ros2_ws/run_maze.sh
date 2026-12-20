#!/usr/bin/env bash
set -euo pipefail

workspace_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$workspace_dir"
runs_dir="$workspace_dir/../RobotWork/runs"
model_file=''
launch_args=()
for argument in "$@"; do
    case "$argument" in
        model:=*) model_file=${argument#model:=} ;;
        runs_dir:=*) runs_dir=${argument#runs_dir:=}; launch_args+=("$argument") ;;
        *) launch_args+=("$argument") ;;
    esac
done

if [[ -z "$model_file" ]]; then
    mapfile -t models < <(/usr/bin/python3 - "$runs_dir" <<'PY'
from pathlib import Path
import json
import sys

paths = sorted(Path(sys.argv[1]).expanduser().rglob('q_table.json'),
               key=lambda path: (path.stat().st_mtime_ns, str(path)), reverse=True)
for path in paths:
    try:
        config = json.loads((path.parent / 'config.json').read_text())
        if config.get('action_names') == ['forward', 'left_90', 'right_90']:
            print(path.resolve())
    except (OSError, ValueError, AttributeError):
        continue
PY
)
    printf '请选择本次运行的训练模型：\n'
    printf '仅列出三动作模型；旧四动作模型需要重新训练。\n'
    for index in "${!models[@]}"; do
        printf '  %d) %s\n' "$((index + 1))" "${models[index]}"
    done
    while [[ -z "$model_file" ]]; do
        if ! read -r -p '输入模型编号、运行目录名或 q_table.json 路径（不含引号）：' selection; then
            printf '\n未选择模型，启动已取消。\n' >&2
            exit 1
        fi
        if [[ "$selection" =~ ^[0-9]+$ && ${#selection} -le 6 ]]; then
            number=$((10#$selection))
            if (( number >= 1 && number <= ${#models[@]} )); then
                model_file=${models[number - 1]}
            else
                printf '模型编号无效，请重新输入。\n' >&2
            fi
        elif [[ -n "$selection" ]]; then
            model_file=$selection
        fi
    done
fi

# Resolve before launch; selecting a run directory is shorthand for its Q table.
model_file=$(/usr/bin/python3 - "$model_file" "$runs_dir" <<'PY'
from pathlib import Path
import json
import sys

path = Path(sys.argv[1]).expanduser()
if not path.exists() and not path.is_absolute():
    path = Path(sys.argv[2]).expanduser() / path
if path.is_dir():
    path /= 'q_table.json'
if not path.is_file() or not (path.parent / 'config.json').is_file():
    sys.exit(f'找不到模型或同目录 config.json：{path}')
try:
    config = json.loads((path.parent / 'config.json').read_text())
except (OSError, ValueError) as error:
    sys.exit(f'无法读取模型配置：{error}')
if not isinstance(config, dict) or config.get('action_names') != ['forward', 'left_90', 'right_90']:
    sys.exit('当前仅支持前进、左转90°、右转90°；旧四动作模型需重新训练。')
print(path.resolve())
PY
)
printf '本次模型：%s\n' "$model_file"

set +u
source /opt/ros/humble/setup.bash
set -u
# ROS Humble uses Ubuntu's Python packages. Pin both colcon's interpreter and
# CMake's interpreter, including when an earlier build cached a training venv.
/usr/bin/python3 /usr/bin/colcon build --symlink-install --packages-select maze_bringup \
    --cmake-args -DPython3_EXECUTABLE:FILEPATH=/usr/bin/python3
set +u
source "$workspace_dir/install/setup.bash"
set -u
exec /usr/bin/python3 /opt/ros/humble/bin/ros2 launch maze_bringup maze.launch.py \
    "${launch_args[@]}" "model:=$model_file"
