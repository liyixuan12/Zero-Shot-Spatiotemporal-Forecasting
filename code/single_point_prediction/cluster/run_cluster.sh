#!/bin/bash
# ============================================================================
# 集群快速使用脚本
# 用于快速生成和提交作业
# ============================================================================
#
# 使用方法:
#   ./run_cluster.sh transformer 8 4 100
#   ./run_cluster.sh lstm 8 4 100
#   ./run_cluster.sh ablation
#
# ============================================================================

# 检查参数
if [ $# -lt 1 ]; then
    echo "用法: $0 <model_type> [window_size] [num_future_slots] [epochs]"
    echo ""
    echo "模型类型:"
    echo "  transformer  - Transformer多步预测"
    echo "  lstm         - LSTM窗口预测"
    echo "  ablation     - 运行消融实验"
    echo ""
    echo "示例:"
    echo "  $0 transformer 8 4 100"
    echo "  $0 lstm 12 4 150"
    echo "  $0 ablation"
    exit 1
fi

MODEL_TYPE=$1
WINDOW_SIZE=${2:-8}
NUM_FUTURE_SLOTS=${3:-4}
EPOCHS=${4:-100}

# 获取脚本所在目录
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_DIR="$(dirname $(dirname $SCRIPT_DIR))"

echo "=============================================="
echo "集群作业提交"
echo "=============================================="
echo "模型类型: $MODEL_TYPE"
echo "窗口大小: $WINDOW_SIZE"
echo "预测槽数: $NUM_FUTURE_SLOTS"
echo "训练轮数: $EPOCHS"
echo "项目目录: $PROJECT_DIR"
echo "=============================================="

# 检测调度系统
if command -v sbatch &> /dev/null; then
    SCHEDULER="slurm"
    SUBMIT_CMD="sbatch"
elif command -v qsub &> /dev/null; then
    SCHEDULER="pbs"
    SUBMIT_CMD="qsub"
else
    echo "错误: 未检测到SLURM或PBS调度系统"
    echo "请手动运行训练脚本"
    exit 1
fi

echo "检测到调度系统: $SCHEDULER"
echo ""

# 创建临时作业脚本
TEMP_SCRIPT=$(mktemp)

case $MODEL_TYPE in
    transformer)
        if [ "$SCHEDULER" = "slurm" ]; then
            cat > $TEMP_SCRIPT << EOF
#!/bin/bash
#SBATCH --job-name=transformer_w${WINDOW_SIZE}_f${NUM_FUTURE_SLOTS}
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00

cd $PROJECT_DIR
mkdir -p logs single_point_prediction/results

python single_point_prediction/transformer_multistep_train.py \\
    --window_size $WINDOW_SIZE \\
    --num_future_slots $NUM_FUTURE_SLOTS \\
    --epochs $EPOCHS \\
    --hidden_dim 32 \\
    --transformer_layers 4 \\
    --batch_size 128 \\
    --accelerator gpu
EOF
        else
            cat > $TEMP_SCRIPT << EOF
#!/bin/bash
#PBS -N transformer_w${WINDOW_SIZE}_f${NUM_FUTURE_SLOTS}
#PBS -o logs/transformer.out
#PBS -e logs/transformer.err
#PBS -l nodes=1:ppn=8:gpus=1
#PBS -l mem=32gb
#PBS -l walltime=04:00:00

cd $PROJECT_DIR
mkdir -p logs single_point_prediction/results

python single_point_prediction/transformer_multistep_train.py \\
    --window_size $WINDOW_SIZE \\
    --num_future_slots $NUM_FUTURE_SLOTS \\
    --epochs $EPOCHS \\
    --hidden_dim 32 \\
    --transformer_layers 4 \\
    --batch_size 128 \\
    --accelerator gpu
EOF
        fi
        ;;
    
    lstm)
        if [ "$SCHEDULER" = "slurm" ]; then
            cat > $TEMP_SCRIPT << EOF
#!/bin/bash
#SBATCH --job-name=lstm_w${WINDOW_SIZE}_f${NUM_FUTURE_SLOTS}
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=02:00:00

cd $PROJECT_DIR
mkdir -p logs single_point_prediction/results

python single_point_prediction/window_multistep_train.py \\
    --window_size $WINDOW_SIZE \\
    --num_future_slots $NUM_FUTURE_SLOTS \\
    --model_type lstm \\
    --epochs $EPOCHS \\
    --lstm_hidden 64 \\
    --lstm_layers 2 \\
    --batch_size 256 \\
    --accelerator gpu
EOF
        else
            cat > $TEMP_SCRIPT << EOF
#!/bin/bash
#PBS -N lstm_w${WINDOW_SIZE}_f${NUM_FUTURE_SLOTS}
#PBS -o logs/lstm.out
#PBS -e logs/lstm.err
#PBS -l nodes=1:ppn=8:gpus=1
#PBS -l mem=16gb
#PBS -l walltime=02:00:00

cd $PROJECT_DIR
mkdir -p logs single_point_prediction/results

python single_point_prediction/window_multistep_train.py \\
    --window_size $WINDOW_SIZE \\
    --num_future_slots $NUM_FUTURE_SLOTS \\
    --model_type lstm \\
    --epochs $EPOCHS \\
    --lstm_hidden 64 \\
    --lstm_layers 2 \\
    --batch_size 256 \\
    --accelerator gpu
EOF
        fi
        ;;
    
    ablation)
        echo "提交消融实验作业..."
        $SUBMIT_CMD $SCRIPT_DIR/slurm_ablation.sh
        exit 0
        ;;
    
    *)
        echo "错误: 未知的模型类型 '$MODEL_TYPE'"
        echo "支持的类型: transformer, lstm, ablation"
        exit 1
        ;;
esac

# 显示生成的脚本
echo "生成的作业脚本:"
echo "----------------------------------------------"
cat $TEMP_SCRIPT
echo "----------------------------------------------"
echo ""

# 确认提交
read -p "是否提交此作业? (y/n): " confirm
if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
    JOB_ID=$($SUBMIT_CMD $TEMP_SCRIPT)
    echo ""
    echo "作业已提交!"
    echo "作业ID: $JOB_ID"
    echo ""
    echo "常用命令:"
    if [ "$SCHEDULER" = "slurm" ]; then
        echo "  查看状态: squeue -u \$USER"
        echo "  查看日志: tail -f logs/*.out"
        echo "  取消作业: scancel <job_id>"
    else
        echo "  查看状态: qstat -u \$USER"
        echo "  查看日志: tail -f logs/*.out"
        echo "  取消作业: qdel <job_id>"
    fi
else
    echo "已取消提交"
fi

# 清理临时文件
rm -f $TEMP_SCRIPT
