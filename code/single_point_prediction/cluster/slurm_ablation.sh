#!/bin/bash
#SBATCH --job-name=window_ablation
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --partition=gpu

# ============================================================================
# 窗口大小消融实验 - SLURM批量作业
# ============================================================================

echo "=============================================="
echo "窗口大小消融实验"
echo "作业ID: $SLURM_JOB_ID"
echo "开始时间: $(date)"
echo "=============================================="

# 加载环境
# module load cuda/11.8
# source activate presence_prediction

cd /path/to/Code_0122

mkdir -p logs
mkdir -p single_point_prediction/results/window_ablation

export PYTHONUNBUFFERED=1

# ============================================================================
# 消融实验: 不同窗口大小 × 不同模型
# ============================================================================

EPOCHS=50
NUM_FUTURE_SLOTS=4

echo ""
echo "开始消融实验..."
echo "窗口大小: 4, 8, 12, 16"
echo "模型类型: lstm, transformer"
echo ""

# 实验1: 不同窗口大小 + LSTM
for WINDOW in 4 8 12 16; do
    echo "=========================================="
    echo "实验: LSTM, 窗口=$WINDOW"
    echo "=========================================="
    
    python single_point_prediction/window_multistep_train.py \
        --window_size $WINDOW \
        --num_future_slots $NUM_FUTURE_SLOTS \
        --model_type lstm \
        --lstm_hidden 64 \
        --lstm_layers 2 \
        --epochs $EPOCHS \
        --batch_size 256 \
        --num_workers 4 \
        --accelerator gpu
    
    echo "LSTM 窗口=$WINDOW 完成"
    echo ""
done

# 实验2: 不同窗口大小 + Transformer
for WINDOW in 4 8 12 16; do
    echo "=========================================="
    echo "实验: Transformer, 窗口=$WINDOW"
    echo "=========================================="
    
    python single_point_prediction/transformer_multistep_train.py \
        --window_size $WINDOW \
        --num_future_slots $NUM_FUTURE_SLOTS \
        --hidden_dim 32 \
        --transformer_layers 4 \
        --epochs $EPOCHS \
        --batch_size 128 \
        --num_workers 4 \
        --accelerator gpu
    
    echo "Transformer 窗口=$WINDOW 完成"
    echo ""
done

echo ""
echo "=============================================="
echo "所有消融实验完成!"
echo "结束时间: $(date)"
echo "=============================================="
