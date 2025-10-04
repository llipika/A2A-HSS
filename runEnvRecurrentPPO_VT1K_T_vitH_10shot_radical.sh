#!/bin/bash

# 指定Python解释器的路径，如果需要的话
# python_path=/path/to/your/python

# 使用指定的Python解释器（如果设置了python_path变量）或默认的Python解释器运行train.py
# python_path变量仅在Python不在PATH环境变量中时需要
# ${python_path:-python} 是一个默认值表达式，如果python_path未设置，则使用python

export CUDA_VISIBLE_DEVICES=1

python train_with_envAll_contrib_radical.py --exp_name VT1K_T --checkpoint ./segment_anything/sam_vit_h_4b8939.pth --model_type vit_h  --total_timesteps 10000 --sb3_batchsize 16 --n_steps 16 --sb3_lr 0.0005 --img_dir ./dataset/RGB/RGB-Tdataset1000/T --label_dir ./dataset/RGB/RGB-Tdataset1000/GT --train_txt ./dataset/RGB/RGB-Tdataset1000/train_VT1K@1_10.txt --val_txt ./dataset/RGB/RGB-Tdataset1000/VT1K_val.txt --training_sample_selection SingleResidual

