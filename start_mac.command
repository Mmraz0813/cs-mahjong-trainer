#!/bin/bash
set -e
cd "$(dirname "$0")"

PORT=8765

if [ ! -d ".venv" ]; then
  echo ">>> 首次启动：正在创建 Python 虚拟环境并安装依赖（约 1 分钟）..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install numpy numba pyyaml fastapi uvicorn torch
fi

# Detect Mac Mini LAN IP (Wi-Fi en0 or Ethernet en1 / fallback)
LAN_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || ifconfig | awk '/inet / && $2 !~ /^127\./ {print $2; exit}')

echo "================================================================"
echo "  《长沙麻将训练器》3D 雀楼牌桌 · 局域网全端服务已启动"
echo "----------------------------------------------------------------"
echo "  Mac 本机打开：      http://127.0.0.1:${PORT}"
if [ -n "$LAN_IP" ]; then
  echo "  手机 / iPad 打开：  http://${LAN_IP}:${PORT}"
  echo "  （确保手机/iPad 与 Mac Mini 连接同一 Wi-Fi）"
else
  echo "  手机 / iPad 打开：  http://<本机局域网IP>:${PORT}"
fi
echo "  提示：如 macOS 弹出防火墙询问是否允许传入连接，请点【允许】"
echo "================================================================"

(
  for i in $(seq 1 40); do
    if curl -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
      open "http://127.0.0.1:${PORT}"
      break
    fi
    sleep 0.5
  done
) &

PYTHONPATH=. .venv/bin/uvicorn trainer_app.server:app --host 0.0.0.0 --port "${PORT}"
