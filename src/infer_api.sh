#! /bin/bash

# 定义变量
ROOT_DIR="/home/mohongyi/00-proj/pharmreg-terminology-extract"
OUTPUT_DIR="deepseek-R1-zeroshot"
mkdir -p "$ROOT_DIR/data/outputs/$OUTPUT_DIR"

# 获取当前时间戳 (格式: 年-月-日-时-分-秒)
CURRENT_TIME=$(date +"%Y-%m-%d-%H-%M-%S")

# 使用变量拼接路径
nohup /home/mohongyi/miniconda3/envs/mhy-lf/bin/python -u "$ROOT_DIR/src/inference_api.py" > "$ROOT_DIR/data/outputs/$OUTPUT_DIR/test_${CURRENT_TIME}.log" 2>&1 &