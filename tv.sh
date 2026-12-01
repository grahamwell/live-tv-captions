#!/bin/bash
# tv.sh - start the phone-controlled TV captions on Linux
# (the Linux counterpart of tv.bat). Assumes the virtual environment
# ~/tvenv described in README.md; pass any tv_controller.py options,
# e.g.  ./tv.sh --screen 0
cd "$(dirname "$0")" || exit 1
source "$HOME/tvenv/bin/activate" || { echo "No ~/tvenv: see README.md"; exit 1; }

# faster-whisper finds the pip-installed CUDA libraries this way. Newer nvidia
# wheels are namespace packages (no __file__), hence __path__.
export LD_LIBRARY_PATH=$(python3 -c 'import nvidia.cublas.lib, nvidia.cudnn.lib; print(list(nvidia.cublas.lib.__path__)[0] + ":" + list(nvidia.cudnn.lib.__path__)[0])')

# Deno: the JavaScript runtime yt-dlp needs for YouTube.
export PATH="$HOME/.deno/bin:$PATH"

exec python3 tv_controller.py "$@"
