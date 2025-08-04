#!/bin/bash

ENV_PATH="/home/mohongyi/miniconda3/envs/mhy-lf/bin/python"
ROOT_DIR="/home/mohongyi/00-proj/PharmReg-TermMining"

# 获取当前时间戳 (格式: 年-月-日-时-分-秒)
CURRENT_TIME=$(date +"%Y-%m-%d-%H-%M-%S")

nohup $ENV_PATH -u "$ROOT_DIR/src/03_train_llm.py" \
  --model_name_or_path "$ROOT_DIR/model_cache/Qwen2.5-7B-Instruct" \
  --dataset_dir "$ROOT_DIR/data/datasets" \
  --output_dir "$ROOT_DIR/checkpoints" \
  --use_flash_attn2 True \
  --num_train_epochs 3 \
  --per_device_train_batch_size 4 \
  --learning_rate 1e-5 \
  --max_length 1024 > "$ROOT_DIR/train_${CURRENT_TIME}.log" 2>&1 &