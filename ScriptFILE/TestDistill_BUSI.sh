#!/bin/bash

# 指定Python解释器的路径，如果需要的话
# python_path=/path/to/your/python

# 使用指定的Python解释器（如果设置了python_path变量）或默认的Python解释器运行train.py
# python_path变量仅在Python不在PATH环境变量中时需要
# ${python_path:-python} 是一个默认值表达式，如果python_path未设置，则使用python

export CUDA_VISIBLE_DEVICES=0

python DistillResultOnTestSet_BUSI.py --exp_name BUSI --checkpoint ./segment_anything/sam_vit_h_4b8939.pth --model_type vit_h  --total_timesteps 10000 --sb3_batchsize 16 --n_steps 16 --sb3_lr 0.0005 --img_dir ./dataset/Medical/Dataset_BUSI_with_GT --label_dir ./dataset/Medical/Dataset_BUSI_with_GT --train_txt ./dataset/Medical/Dataset_BUSI_with_GT/train_BUSI@1_10.txt --val_txt ./dataset/Medical/Dataset_BUSI_with_GT/search_300.txt --training_sample_selection Three