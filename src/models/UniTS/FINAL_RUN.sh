#!/bin/bash

echo "--- 开始运行 ---"
echo " "

echo "步骤 3: 正在清理所有 __pycache__ 目录..."
find ../.. -type d -name "__pycache__" -exec rm -rf {} +

echo " "
echo "修复与清理完成！"
echo "--- 正在启动测试运行 ---"
echo " "
export WANDB_USER="wz2249858202-sjtu"

torchrun --nnodes 1 --nproc-per-node=1  --master_port 4444  run.py \
  --is_training 1 \
  --model_id UniTS_sup_ \
  --model UniTS \
  --task_name anomaly_detection \
  --prompt_num 10 \
  --patch_len 16 \
  --stride 16 \
  --e_layers 3 \
  --d_model 128 \
  --des 'Exp' \
  --itr 1 \
  --lradj finetune_anl \
  --weight_decay 5e-6 \
  --train_epochs 20 \
  --batch_size 64 \
  --acc_it 32 \
  --dropout 0 \
  --debug online \
  --dataset_name wesad \
  --project_name wesad_units_pretrained_d128_kfold \
  --pretrained_weight pretrain_checkpoint.pth \
  --clip_grad 100 \
  --task_data_config_path wesad.yaml \
  --anomaly_ratio 7

echo "--- 训练完成 ---"