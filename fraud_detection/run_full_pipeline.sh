#!/bin/bash
# TIME-MOE 欺诈检测完整实验启动脚本
# 使用方式: bash run_full_pipeline.sh [stage]

set -e

PROJECT_DIR="/Users/matt/Exp"
DATA_DIR="/Users/matt/ieee-fraud-detection"
OUTPUT_BASE="$PROJECT_DIR/outputs"

STAGE=${1:-"all"}

echo "=========================================="
echo "TIME-MOE 欺诈检测实验"
echo "=========================================="
echo "项目目录: $PROJECT_DIR"
echo "数据目录: $DATA_DIR"
echo "输出目录: $OUTPUT_BASE"
echo "阶段: $STAGE"
echo "=========================================="

# 创建输出目录
mkdir -p "$OUTPUT_BASE/ieee_preprocessed"
mkdir -p "$OUTPUT_BASE/timemoe_fraud"

# 阶段 1: 数据预处理
if [ "$STAGE" == "all" ] || [ "$STAGE" == "preprocess" ]; then
    echo ""
    echo "[阶段 1] 数据预处理"
    echo "=========================================="

    python3 "$PROJECT_DIR/src/preprocess_ieee.py" \
        --transaction_path "$DATA_DIR/train_transaction.csv" \
        --identity_path "$DATA_DIR/train_identity.csv" \
        --output_dir "$OUTPUT_BASE/ieee_preprocessed" \
        --seq_len 25 \
        --seed 42

    echo "预处理完成!"
fi

# 阶段 2: 完整训练
if [ "$STAGE" == "all" ] || [ "$STAGE" == "train" ]; then
    echo ""
    echo "[阶段 2] 模型训练"
    echo "=========================================="

    # 获取最新预处理数据时间戳
    LATEST_TS=$(ls -t "$OUTPUT_BASE/ieee_preprocessed"/metadata_*.json 2>/dev/null | head -1 | sed 's/.*metadata_\([0-9]*\).json/\1/')

    if [ -z "$LATEST_TS" ]; then
        echo "错误: 未找到预处理数据，请先运行预处理阶段"
        exit 1
    fi

    echo "使用数据时间戳: $LATEST_TS"

    python3 "$PROJECT_DIR/src/train_timemoe_fraud.py" \
        --data_dir "$OUTPUT_BASE/ieee_preprocessed" \
        --output_dir "$OUTPUT_BASE/timemoe_fraud" \
        --timestamp "$LATEST_TS" \
        --seed 42

    echo "训练完成!"
fi

# 阶段 3: 评估
if [ "$STAGE" == "all" ] || [ "$STAGE" == "eval" ]; then
    echo ""
    echo "[阶段 3] 评估"
    echo "=========================================="

    # 查找最佳模型
    BEST_MODEL=$(ls -t "$OUTPUT_BASE/timemoe_fraud"/best_model_*.pt 2>/dev/null | head -1)

    if [ -z "$BEST_MODEL" ]; then
        echo "警告: 未找到训练好的模型"
    else
        echo "最佳模型: $BEST_MODEL"
        # TODO: 添加评估脚本
    fi
fi

echo ""
echo "=========================================="
echo "实验完成!"
echo "=========================================="