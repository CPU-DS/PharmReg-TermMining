#! /bin/bash

# 定义变量
PY_NAME="filter_notcompword.py"

ROOT_DIR="/home/mohongyi/00-proj/pharmreg-terminology-extract"
OUTPUT_DIR="术语筛选/删除不规范词"
mkdir -p "$ROOT_DIR/data/outputs/$OUTPUT_DIR"

# 获取当前时间戳 (格式: 年-月-日-时-分-秒)
CURRENT_TIME=$(date +"%Y-%m-%d-%H-%M-%S")

# 使用变量拼接路径
nohup /home/mohongyi/miniconda3/envs/mhy-lf/bin/python -u "$ROOT_DIR/src/$PY_NAME" > "$ROOT_DIR/data/outputs/$OUTPUT_DIR/删除不规范_${CURRENT_TIME}.log" 2>&1 &