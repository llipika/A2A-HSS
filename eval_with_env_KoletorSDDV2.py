import sys
import os
import torch
from torchvision import transforms
import torch.backends.cudnn as cudnn
import numpy as np
import cv2
import gymnasium 
import pdb
from stable_baselines3 import PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.env_checker import check_env
from controller import Controller
from augement_policy import Policy
from config import get_args
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry, SamPredictor
from FT_utils import img_loader, forward_point_cv2, eval_gt_pred, update_record
from PromptToAdapt import Prompt2Adapt
from PromptToAdaptAll import Prompt2AdaptAll
from datetime import datetime
from logger import Logger
 




def main(args):
    
    print(args.val_txt)
    
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    cudnn.benchmark = True
    torch.manual_seed(args.seed)
    cudnn.enabled = True
    torch.cuda.manual_seed(args.seed)

    # SAM
    print("Loading model...")
    sam = sam_model_registry[args.model_type](checkpoint=args.checkpoint)
    _ = sam.to(device)
    predictor = SamPredictor(sam) # predictor is set up

    # Controller
    #controller = Controller(args).to(device)
    #controller_optimizer = torch.optim.SGD(controller.parameters(), args.controller_lr, momentum=0.9)
    
    # load_controller
    #save_dict = "./save_dir/1203.pt.tar"
    #checkpoints = torch.load(save_dict)
    #controller.load_state_dict(checkpoints['controller_state'])

    #baseline = None
    #best_mIoU_record = []
    #best_p_dict = []
    #best_iter_record = []
    len_save = args.save_policy_len
    #best_p_val_dict = [0 for i in range(len_save)]
    
    transform = transforms.Compose([transforms.Resize((1024,1024), interpolation = transforms.InterpolationMode.BICUBIC, antialias = True)])
    
    mode = "val"
    
    img_dir = args.img_dir
    label_dir = args.label_dir
    train_txt = args.train_txt
    val_txt = args.val_txt
    
    if mode == 'train':
        ann_file = open(train_txt, "r")
    elif mode == 'val':
        ann_file = open(val_txt, "r")
    else:
        ann_file = open(val_txt, "r")
    content = ann_file.read()
    imgs_list = content.splitlines()

    #pdb.set_trace()
    img_stack = np.zeros((100,1024,1024,3))
    gt_mask_stack = np.zeros((100,1024,1024))

    for i in range(100):
        
        #pdb.set_trace()
        
        img_name = imgs_list[i].split(".")[0]
        img_path = os.path.join(img_dir, img_name + ".png")
        #img_path_png = os.path.join(img_dir, img_name + ".png")
        label_path = os.path.join(label_dir, img_name + "_GT.png")
        #label_path_png = os.path.join(label_dir, img_name + ".png")
        #label = img_loader(label_path, "L")
        
        #gt_masks_tensor = torch.from_numpy(np.array(label)).float() / 255.0
        #gt_masks_tensor = gt_masks_tensor.unsqueeze(0).to(device)

        img = cv2.imread(img_path)
        #if img is None:
        #    img = cv2.imread(img_path_png)
        img = torch.from_numpy(img)
        img = img.permute(2,0,1)
        img_resize = transform(img)
        img_stack[i] = img_resize.numpy().transpose(1,2,0)
        img_stack = img_stack.astype(np.uint8)
        
        gt_mask = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        #if gt_mask is None:
        #    gt_mask = cv2.imread(label_path_png, cv2.IMREAD_GRAYSCALE)
        gt_mask = torch.from_numpy(gt_mask)
        gt_mask_resize = transform(gt_mask.unsqueeze(0))
        gt_mask_stack[i] = gt_mask_resize.squeeze().numpy()
        gt_mask_stack = gt_mask_stack.astype(np.uint8)
    

    policy_list = [[{0: {'op': 'sharpen_lowpass', 'magnitude': 4}}, {0: {'op': 'sharpen_lowpass', 'magnitude': 7}}, {0: {'op': 'gaussianBlur', 'magnitude': 7}}], [{0: {'op': 'contrast_up', 'magnitude': 7}}, {0: {'op': 'contrast_up', 'magnitude': 9}}, {0: {'op': 'boxFilter', 'magnitude': 8}}], [{0: {'op': 'sharpen_gaussian', 'magnitude': 4}}, {0: {'op': 'contrast_up', 'magnitude': 7}}, {0: {'op': 'gaussianBlur', 'magnitude': 7}}], [{0: {'op': 'sharpen_gaussian', 'magnitude': 8}}, {0: {'op': 'meanBlur', 'magnitude': 1}}, {0: {'op': 'sharpen_gaussian', 'magnitude': 7}}], [{0: {'op': 'sharpen_gaussian', 'magnitude': 5}}, {0: {'op': 'brightness_up', 'magnitude': 7}}, {0: {'op': 'boxFilter', 'magnitude': 9}}], [{0: {'op': 'meanBlur', 'magnitude': 8}}, {0: {'op': 'gamma_corrected', 'magnitude': 6}}, {0: {'op': 'RetinexBrightUp', 'magnitude': 6}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'saturation_up', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'saturation_up', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 8}}], [{0: {'op': 'medianBlur', 'magnitude': 2}}, {0: {'op': 'meanBlur', 'magnitude': 9}}, {0: {'op': 'RetinexBrightUp', 'magnitude': 4}}], [{0: {'op': 'ImageDeblurring', 'magnitude': 7}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}, {0: {'op': 'ImageDeblurring', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'saturation_up', 'magnitude': 7}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 7}}, {0: {'op': 'saturation_up', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 8}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 7}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'contrast_up', 'magnitude': 8}}, {0: {'op': 'saturation_up', 'magnitude': 4}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}], [{0: {'op': 'ImageDeblurring', 'magnitude': 8}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 7}}], [{0: {'op': 'contrast_up', 'magnitude': 7}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}, {0: {'op': 'gaussianBlur', 'magnitude': 9}}]]
    validation_performance = []
    #pdb.set_trace()
    for p in policy_list:
        mIoU_list = []
        for i in range(img_stack.shape[0]):
            obs = Policy(args, img_stack[i], p)
            obs = cv2.cvtColor(obs, cv2.COLOR_BGR2RGB)
            predictor.set_image(obs)
            gt_mask = gt_mask_stack[i]
            input_point = forward_point_cv2(gt_mask)
            input_label = np.array([1])

            pred_mask, _, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            box=None,
            multimask_output=False,
            )

            pred_masks_tensor = torch.from_numpy(pred_mask).to(device).float()
            gt_masks_tensor = torch.from_numpy(gt_mask).float() / 255.0
            gt_masks_tensor = gt_masks_tensor.unsqueeze(0).to(device)

            IoU_cost = eval_gt_pred(gt_masks_tensor, pred_masks_tensor)

            mIoU_list.append(IoU_cost.cpu().numpy().item())
            
        print(mIoU_list)
        
        validation_performance.append(np.mean(mIoU_list))
        
    print(validation_performance)
    print(policy_list)
    pdb.set_trace()
if __name__ == '__main__':
    args = get_args()
    main(args)