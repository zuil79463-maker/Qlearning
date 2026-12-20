#!/usr/bin/env bash
# Ubuntu 22.04: install ROS 2 Humble and configure the invoking user's Bash.
set -Eeuo pipefail

source /etc/os-release
if [[ ${ID:-} != ubuntu || ${VERSION_ID:-} != 22.04 ]]; then
    printf 'This installer requires Ubuntu 22.04.\n' >&2
    exit 1
fi
if (( EUID == 0 )); then
    printf 'Run as your normal user; the installer uses sudo where needed.\n' >&2
    exit 1
fi

project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
workspace_dir="$project_dir/ros2_ws"
download_dir=$(mktemp -d /tmp/qlearning-ros2-install.XXXXXX)
trap 'rm -rf -- "$download_dir"' EXIT

# Check command access; sudo -v may prompt even with NOPASSWD rules.
sudo -n true
curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time 180 \
    https://github.com/ros-infrastructure/ros-apt-source/releases/download/1.3.0/ros2-apt-source_1.3.0.jammy_all.deb \
    --output "$download_dir/ros2-apt-source.deb"
printf '%s  %s\n' \
    110b9a462d55252decb8b7c816f61c2ba0d9890ce5fb93ac504e97cae5860d76 \
    "$download_dir/ros2-apt-source.deb" | sha256sum --check
sudo dpkg --install "$download_dir/ros2-apt-source.deb"

# Use the USTC mirror for this machine's network, preserving the official key.
sudo cp --dereference --no-clobber /etc/apt/sources.list.d/ros2.sources \
    /etc/apt/sources.list.d/ros2.sources.before-ustc.save
sudo sed --in-place \
    -e 's|http://packages.ros.org/ros2/ubuntu|https://mirrors.ustc.edu.cn/ros2/ubuntu|' \
    -e 's/^Types: deb deb-src$/Types: deb/' \
    -e '/^Architectures:/d' \
    -e "/^Components:/a Architectures: $(dpkg --print-architecture)" \
    /etc/apt/sources.list.d/ros2.sources

# Refresh Ubuntu and ROS indexes without involving unrelated third-party repos.
mkdir "$download_dir/sources.list.d"
chmod 755 "$download_dir" "$download_dir/sources.list.d"
source_count=0
for source_file in /etc/apt/sources.list.d/ros2*.sources /etc/apt/sources.list.d/ros2*.list; do
    if [[ -f "$source_file" ]]; then
        ln -s "$source_file" "$download_dir/sources.list.d/$(basename "$source_file")"
        source_count=$((source_count + 1))
    fi
done
if (( source_count == 0 )); then
    printf 'ROS apt source was not configured; stopping.\n' >&2
    exit 1
fi
sudo apt-get update \
    -o Dir::Etc::sourcelist=/etc/apt/sources.list \
    -o Dir::Etc::sourceparts="$download_dir/sources.list.d" \
    -o APT::Update::Error-Mode=any \
    -o Acquire::Retries=2 \
    -o Acquire::http::Timeout=30 \
    -o Acquire::https::Timeout=30
sudo apt-get install --yes --no-remove ros-humble-desktop ros-dev-tools

if [[ ! -f /etc/ros/rosdep/sources.list.d/20-default.list ]]; then
    curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 --max-time 60 \
        https://mirrors.ustc.edu.cn/rosdistro/rosdep/sources.list.d/20-default.list \
        --output "$download_dir/20-default.list"
    sed --in-place \
        's|https://raw.githubusercontent.com/ros/rosdistro/master|https://mirrors.ustc.edu.cn/rosdistro|g' \
        "$download_dir/20-default.list"
    sudo install -d -m 755 /etc/ros/rosdep/sources.list.d
    sudo install -m 644 "$download_dir/20-default.list" /etc/ros/rosdep/sources.list.d/20-default.list
fi
export ROSDISTRO_INDEX_URL=https://mirrors.ustc.edu.cn/rosdistro/index-v4.yaml
rosdep update --rosdistro humble

mkdir -p "$workspace_dir/src"
(
    set +u
    source /opt/ros/humble/setup.bash
    cd "$workspace_dir"
    colcon build --symlink-install
)

# Back up the shell config once and keep subsequent runs idempotent.
python3 - "$workspace_dir" <<'PY'
from pathlib import Path
import shlex
import shutil
import sys

bashrc = Path.home() / '.bashrc'
original = bashrc.read_text() if bashrc.exists() else ''
begin = '# >>> Qlearning ROS 2 Humble >>>'
end = '# <<< Qlearning ROS 2 Humble <<<'
if begin in original:
    first, remainder = original.split(begin, 1)
    if end not in remainder:
        raise SystemExit('Incomplete ROS block in .bashrc; please inspect it.')
    _, last = remainder.split(end, 1)
    original = first.rstrip('\n') + last
backup = bashrc.with_name('.bashrc.before-ros2-humble')
if bashrc.exists() and not backup.exists():
    shutil.copy2(bashrc, backup)
overlay = shlex.quote(str(Path(sys.argv[1]) / 'install/setup.bash'))
block = f'''{begin}
export ROSDISTRO_INDEX_URL=https://mirrors.ustc.edu.cn/rosdistro/index-v4.yaml
if [ -f /opt/ros/humble/setup.bash ]; then
    source /opt/ros/humble/setup.bash
    if [ -f {overlay} ]; then
        source {overlay}
    fi
fi
{end}
'''
bashrc.write_text(original.rstrip('\n') + '\n\n' + block)
PY
printf '\nROS 2 Humble configured. Workspace: %s\nOpen a new terminal or run: source ~/.bashrc\n' "$workspace_dir"
