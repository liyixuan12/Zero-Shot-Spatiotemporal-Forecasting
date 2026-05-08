#!/bin/bash
#SBATCH --job-name=lstm_multistep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --partition=gpu

# ============================================================================
# LSTM窗口多步预测 - SLURM集群作业脚本
# ============================================================================

echo "=============================================="
echo "作业ID: $SLURM_JOB_ID"
echo "运行节点: $SLURM_NODELIST"
echo "开始时间: $(date)"
echo "=============================================="

# 加载模块和环境
# module load cuda/11.8
# source activate presence_prediction

cd /path/to/Code_0122  # 修改为您的项目路径

mkdir -p logs
mkdir -p single_point_prediction/results

export PYTHONUNBUFFERED=1

# ============================================================================
# 配置参数
# ============================================================================

WINDOW_SIZE=8
NUM_FUTURE_SLOTS=4
MODEL_TYPE=lstm
LSTM_HIDDEN=64
LSTM_LAYERS=2
EPOCHS=100
BATCH_SIZE=256

# ============================================================================
# 运行训练
# ============================================================================

echo "开始训练 LSTM 多步预测模型..."

python single_point_prediction/window_multistep_train.py \
    --window_size $WINDOW_SIZE \
    --num_future_slots $NUM_FUTURE_SLOTS \
    --model_type $MODEL_TYPE \
    --lstm_hidden $LSTM_HIDDEN \
    --lstm_layers $LSTM_LAYERS \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --bidirectional \
    --num_workers 4 \
    --accelerator gpu

echo "训练完成! 结束时间: $(date)"
