#!/bin/bash
set -e

source /root/miniconda3/etc/profile.d/conda.sh
conda activate simlingo

export CARLA_ROOT=/root/autodl-tmp/carla0915
export WORK_DIR=/root/autodl-tmp/simlingo_liulei

export PYTHONPATH="${CARLA_ROOT}/PythonAPI/carla:${WORK_DIR}:${PYTHONPATH}"

export MASTER_ADDR=localhost
export NCCL_DEBUG=INFO
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HYDRA_FULL_ERROR=1


cd "${WORK_DIR}"

# 官方 SimLingo 预训练权重
SIMLINGO_PRETRAINED=/root/autodl-tmp/models/simlingo/checkpoint/simlingo/simlingo/checkpoints/epoch=013.ckpt/pytorch_model.pt

# 检查预训练模型是否存在
if [ ! -f "${SIMLINGO_PRETRAINED}" ]; then
    echo "ERROR: SimLingo pretrained checkpoint not found."
    echo "${SIMLINGO_PRETRAINED}"
    exit 1
fi

# 第一阶段：冻结原始驾驶模块，仅训练新增交互模块。
# Hydra 将该模型类型写入 .hydra/config.yaml，评估时自动恢复保护逻辑。
# P0：原始 Path + 原始 Initial Speed Waypoints + 交互残差。
# TensorBoard 在当前 Hydra run 目录中写入事件文件；与评估一致使用 BF16。
# 可用 SIMLINGO_BATCH_SIZE 覆盖默认每卡 20（P0 增加冻结基准生成，首次建议小 batch 验证）。
python -c "import tensorboard" || { echo "Install tensorboard: pip install tensorboard"; exit 1; }
# 正式训练
python simlingo_training/train.py \
    experiment=simlingo_lg_seed1 \
    model._target_=simlingo_training.models.preserved_decision_driving.ResidualPreservedDecisionDrivingModel \
    data_module.batch_size="${SIMLINGO_BATCH_SIZE:-20}" \
    gpus=2 \
    name=simlingo_lg_stage1_p0_residual_seed1 \
    precision=bf16-mixed \
    +model.p0_baseline_use_kv_cache="${SIMLINGO_P0_BASELINE_KV_CACHE:-false}" \
    enable_wandb=false \
    "checkpoint='${SIMLINGO_PRETRAINED}'" \
    enable_checkpointing=true
