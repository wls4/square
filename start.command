#!/bin/bash
cd "$(dirname "$0")"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3가 설치되어 있지 않아요. 터미널에서 'xcode-select --install' 또는 python.org에서 설치해 주세요."
  exit 1
fi

if [ ! -d ".venv" ]; then
  echo "🌱 처음 실행이라 가상환경을 만들고 있어요..."
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -q -r requirements.txt

(sleep 1.4 && open "http://127.0.0.1:5055") &
echo "🚀 mgg 웹앱 시작! 브라우저가 자동으로 열려요 (종료하려면 이 창에서 Ctrl+C)"
python3 server.py
