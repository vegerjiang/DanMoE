#!/bin/bash
cd "$(dirname "$0")"
if ! command -v python3 >/dev/null 2>&1; then
  echo "未找到 python3，请先安装 Python 3。"
  read -r -p "按回车退出"
  exit 1
fi
python3 -m pip install -r requirements.txt
python3 play.py
echo
read -r -p "服务已结束，按回车关闭"
