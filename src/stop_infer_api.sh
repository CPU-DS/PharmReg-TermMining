#!/bin/bash

# 查找所有 inference_api.py 的进程
pids=$(ps -ef | grep inference_api.py | grep -v grep | awk '{print $2}')

# 检查是否找到进程
if [ -z "$pids" ]; then
  echo "未找到 inference_api.py 进程。"
  exit 1
fi

# 杀掉所有相关进程
for pid in $pids; do
  echo "正在杀掉进程 PID: $pid ..."
  kill -9 "$pid"
  if [ $? -eq 0 ]; then
    echo "进程 PID: $pid 已成功终止。"
  else
    echo "无法终止进程 PID: $pid。"
  fi
done