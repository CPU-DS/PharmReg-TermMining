#! /bin/bash

# 定义变量
PY_NAME="regex_terms.py"
ENV_NAME="mhy-lf"

# 检查conda是否可用
if ! command -v conda &> /dev/null; then
    echo "错误：未检测到conda，请先安装Anaconda/Miniconda"
    exit 1
fi

# 激活conda环境
echo "正在激活conda环境: ${ENV_NAME}"
source "$(conda info --base)/etc/profile.d/conda.sh"  # 初始化conda
conda activate "${ENV_NAME}"

# 检查环境是否激活成功
if [[ "$CONDA_DEFAULT_ENV" != "${ENV_NAME}" ]]; then
    echo "错误：无法激活环境 ${ENV_NAME}"
    echo "可用环境列表："
    conda env list
    exit 1
fi

echo "成功激活环境: ${ENV_NAME}"

ROOT_DIR="/home/houfengzhen/mohongyi/pharmreg-terminology-extract"
OUTPUT_DIR="正则匹配术语"
mkdir -p "$ROOT_DIR/data/outputs/$OUTPUT_DIR"

# 获取当前时间戳 (格式: 年-月-日-时-分-秒)
CURRENT_TIME=$(date +"%Y-%m-%d-%H-%M-%S")

# 使用变量拼接路径
nohup python -u "$ROOT_DIR/src/$PY_NAME" > "$ROOT_DIR/data/outputs/$OUTPUT_DIR/regex_${CURRENT_TIME}.log" 2>&1 &