#!/bin/bash
# 定义路径
ENV_PATH="/home/mohongyi/miniconda3/envs/mhy-lf/bin/python"
ROOT_DIR="/home/mohongyi/00-proj/PharmReg-TermMining"
OUTPUT_DIR="提取术语"
SAVE_DIR="$ROOT_DIR/data/outputs/$OUTPUT_DIR"
mkdir -p "$SAVE_DIR"

# 获取时间戳
CURRENT_TIME=$(date +"%Y-%m-%d-%H-%M-%S")
LOGPATH="$SAVE_DIR/${CURRENT_TIME}.log"

# 启动命令
# exec >> "$LOGPATH" 2>&1
nohup $ENV_PATH -u "$ROOT_DIR/src/extract_terms.py" \
  --model_path "$ROOT_DIR/model_cache/Qwen2.5-7B-Instruct" \
  --adapter_path "$ROOT_DIR/model_cache/SFT-Adapter" \
  --log_path "$LOGPATH" \
  --save_dir "$SAVE_DIR" >> "$LOGPATH" \
  --num_process 2 2>&1 & 

echo "程序已启动，所有输出重定向到: $LOGPATH"