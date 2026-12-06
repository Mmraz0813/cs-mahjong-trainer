#!/bin/bash
set -e
cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo ">>> 首次启动：正在创建 Python 虚拟环境并安装依赖（约 1 分钟）..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install numpy numba pyyaml fastapi uvicorn torch
fi

echo ">>> 正在启动《长沙麻将训练器》本地服务，服务就绪后自动打开浏览器..."
(
  for i in $(seq 1 40); do
    if curl -sf "http://127.0.0.1:8765/api/status" >/dev/null 2>&1; then
      open "http://127.0.0.1:8765"
      break
    fi
    sleep 0.5
  done
) &
PYTHONPATH=. .venv/bin/uvicorn trainer_app.server:app --host 127.0.0.1 --port 8765
