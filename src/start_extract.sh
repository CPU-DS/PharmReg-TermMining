#!/bin/bash
###
 # @author: mohy
 # @Date: 2025-04-15
### 

# 定义路径
ROOT_DIR="/home/mohongyi/00-proj/pharmreg-terminology-extract"
OUTPUT_DIR="提取术语"
SAVE_DIR="$ROOT_DIR/data/outputs/$OUTPUT_DIR"
mkdir -p "$SAVE_DIR"

# 获取时间戳
CURRENT_TIME=$(date +"%Y-%m-%d-%H-%M-%S")
LOGPATH="$SAVE_DIR/${CURRENT_TIME}.log"

# 启动命令
# exec >> "$LOGPATH" 2>&1
nohup /home/mohongyi/miniconda3/envs/mhy-lf/bin/python -u \
  "$ROOT_DIR/src/extract_terms.py" \
  --model_path "" \
  --adapter_path "" \
  --log_path "$LOGPATH" \
  --save_dir "$SAVE_DIR" >> "$LOGPATH" \
  --num_process 2 2>&1 & 

echo "程序已启动，所有输出重定向到: $LOGPATH"