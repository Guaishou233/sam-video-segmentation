#!/bin/bash
# SAM3视频实例分割应用启动脚本

# 激活sam3 conda环境
source $(conda info --base)/etc/profile.d/conda.sh
conda activate sam3

# 检查是否在正确的环境中
if [ "$CONDA_DEFAULT_ENV" != "sam3" ]; then
    echo "错误: 请先激活sam3 conda环境"
    echo "运行: conda activate sam3"
    exit 1
fi

# 进入segmentation目录
cd "$(dirname "$0")"

# 设置临时目录环境变量，避免权限问题
export TMPDIR="$(pwd)/temp_uploads"
mkdir -p "$TMPDIR"

# 启动应用
echo "正在启动SAM3视频实例分割应用..."
echo ""
echo "使用方法:"
echo "  ./run.sh              # 使用默认GPU（GPU 1，如果有多个GPU）"
echo "  ./run.sh 0            # 使用GPU 0"
echo "  ./run.sh 1            # 使用GPU 1"
echo "  ./run.sh 2            # 使用GPU 2"
echo ""
echo "或者直接运行:"
echo "  python app.py --gpu 0 --port 7860"
echo ""

# 检查是否提供了GPU参数
if [ -n "$1" ]; then
    GPU_ID=$1
    echo "使用指定的GPU: $GPU_ID"
    python app.py --gpu $GPU_ID
else
    echo "使用默认GPU设置"
    python app.py
fi

