#!/bin/bash
#SBATCH --job-name=transformer_multistep
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --partition=gpu

# ============================================================================
# Transformer多步预测 - SLURM集群作业脚本
# ============================================================================
# 
# 使用方法:
#   sbatch slurm_transformer.sh
#
# 查看作业状态:
#   squeue -u $USER
#
# 取消作业:
#   scancel <job_id>
#
# ============================================================================

echo "=============================================="
echo "作业ID: $SLURM_JOB_ID"
echo "运行节点: $SLURM_NODELIST"
echo "开始时间: $(date)"
echo "=============================================="

# 加载必要的模块（根据您的集群配置修改）
# module load cuda/11.8
# module load python/3.10
# module load anaconda

# 激活conda环境（如果使用）
# source activate presence_prediction
# 或者使用虚拟环境
# source /path/to/venv/bin/activate

# 进入项目目录
cd /path/to/Code_0122  # 修改为您的项目路径

# 创建日志目录
mkdir -p logs
mkdir -p single_point_prediction/results

# 设置环境变量
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=0

# ============================================================================
# 配置参数（根据需要修改）
# ============================================================================

WINDOW_SIZE=8
NUM_FUTURE_SLOTS=4
HIDDEN_DIM=32
TRANSFORMER_LAYERS=4
TRANSFORMER_HEADS=4
EPOCHS=100
BATCH_SIZE=128
LEARNING_RATE=0.0005

# ============================================================================
# 运行训练
# ============================================================================

echo ""
echo "开始训练 Transformer 多步预测模型..."
echo "窗口大小: $WINDOW_SIZE"
echo "预测槽数: $NUM_FUTURE_SLOTS"
echo ""

python single_point_prediction/transformer_multistep_train.py \
    --window_size $WINDOW_SIZE \
    --num_future_slots $NUM_FUTURE_SLOTS \
    --hidden_dim $HIDDEN_DIM \
    --transformer_layers $TRANSFORMER_LAYERS \
    --transformer_heads $TRANSFORMER_HEADS \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --learning_rate $LEARNING_RATE \
    --positional_encoding time2vec \
    --num_workers 4 \
    --accelerator gpu

echo ""
echo "=============================================="
echo "训练完成!"
echo "结束时间: $(date)"
echo "=============================================="
