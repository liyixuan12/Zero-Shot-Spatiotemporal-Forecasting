#!/bin/bash
#PBS -N transformer_multistep
#PBS -o logs/transformer_multistep.out
#PBS -e logs/transformer_multistep.err
#PBS -l nodes=1:ppn=8:gpus=1
#PBS -l mem=32gb
#PBS -l walltime=04:00:00
#PBS -q gpu

# ============================================================================
# Transformer多步预测 - PBS集群作业脚本
# ============================================================================

echo "=============================================="
echo "作业ID: $PBS_JOBID"
echo "运行节点: $PBS_NODEFILE"
echo "开始时间: $(date)"
echo "=============================================="

# 进入工作目录
cd $PBS_O_WORKDIR
# 或者指定绝对路径
# cd /path/to/Code_0122

# 加载模块
# module load cuda/11.8
# module load anaconda

# 激活环境
# source activate presence_prediction

mkdir -p logs
mkdir -p single_point_prediction/results

export PYTHONUNBUFFERED=1

# 运行训练
python single_point_prediction/transformer_multistep_train.py \
    --window_size 8 \
    --num_future_slots 4 \
    --hidden_dim 32 \
    --transformer_layers 4 \
    --epochs 100 \
    --batch_size 128 \
    --accelerator gpu

echo "训练完成! 结束时间: $(date)"
