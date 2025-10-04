import sys
import os
import torch
from torchvision import transforms
import torch.backends.cudnn as cudnn
import numpy as np
import cv2
import argparse
import gymnasium 
import pdb
from stable_baselines3 import A2C, PPO
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from controller import Controller
from augement_policy import Policy
from config import get_args
from segment_anything import SamAutomaticMaskGenerator, sam_model_registry, SamPredictor
from FT_utils import img_loader, forward_point_cv2, eval_gt_pred, update_record
from PromptToAdapt import Prompt2Adapt
from PromptToAdaptAll import Prompt2AdaptAll
from datetime import datetime
from logger import Logger
 

def run_random_agent(env, num_episodes=100):
    total_reward = 0.0
    total_length = 0

    for episode in range(num_episodes):
        #pdb.set_trace()
        print("Start episode ", episode)
        obs, info = env.reset()
        done = False
        episode_reward = 0.0
        episode_length = 0

        while True:
            # 随机选择动作
            action = env.action_space.sample()
            
            # 执行动作
            next_obs, reward, terminated, truncated, info = env.step(action)
            
            episode_reward += reward
            episode_length += 1

            if terminated or truncated:
                break

            obs = next_obs

        total_reward += episode_reward
        total_length += episode_length

    avg_reward = total_reward / num_episodes
    avg_length = total_length / num_episodes
    return avg_reward, avg_length


def main(args):
    
    '''
    filename = "log0819"
    log_file_name = f"{filename}.log"
    sys.stdout = Logger(str(log_file_name))
    sys.stderr = Logger(str(log_file_name))
    '''
    
    model_name = str(args.exp_name) + "RecurrentPPO25_P2A_All_" + "lr_" + str(args.sb3_lr) + "_timesteps_" + str(args.total_timesteps) + "_" + str(args.training_sample_selection)
    #log_file_name = f"{model_name}.log"
    #sys.stdout = Logger(str(log_file_name))
    #sys.stderr = Logger(str(log_file_name))
    
    sb3_log_path = "./sb3_log/" + model_name + "/"
    
    sb3_logger = configure(sb3_log_path, ["stdout", "csv", "tensorboard"])
    
    log_file_name = f"{model_name}.log"
    sys.stdout = Logger(str(log_file_name))
    sys.stderr = Logger(str(log_file_name))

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
    
    # load dataset
    img_dir = args.img_dir
    label_dir = args.label_dir
    train_txt = args.train_txt
    val_txt = args.val_txt
    
    mode = "train"
    
    if mode == 'train':
        ann_file = open(train_txt, "r")
    elif mode == 'val':
        ann_file = open(val_txt, "r")
    else:
        ann_file = open(val_txt, "r")
    content = ann_file.read()
    imgs_list = content.splitlines()

    #pdb.set_trace()
    img_stack = np.zeros((len(imgs_list),1024,1024,3))
    gt_mask_stack = np.zeros((len(imgs_list),1024,1024))

    for i in range(len(imgs_list)):
        
        img_name = imgs_list[i].split(".")[0]
        img_path = os.path.join(img_dir, img_name + ".jpg")
        img_path_png = os.path.join(img_dir, img_name + ".png")
        label_path = os.path.join(label_dir, img_name + ".jpg")
        label_path_png = os.path.join(label_dir, img_name + ".png")
        #label = img_loader(label_path, "L")
        
        #gt_masks_tensor = torch.from_numpy(np.array(label)).float() / 255.0
        #gt_masks_tensor = gt_masks_tensor.unsqueeze(0).to(device)

        img = cv2.imread(img_path)
        if img is None:
            img = cv2.imread(img_path_png)
        img = torch.from_numpy(img)
        img = img.permute(2,0,1)
        img_resize = transform(img)
        img_stack[i] = img_resize.numpy().transpose(1,2,0)
        img_stack = img_stack.astype(np.uint8)
        
        gt_mask = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            gt_mask = cv2.imread(label_path_png, cv2.IMREAD_GRAYSCALE)
        gt_mask = torch.from_numpy(gt_mask)
        gt_mask_resize = transform(gt_mask.unsqueeze(0))
        gt_mask_stack[i] = gt_mask_resize.squeeze().numpy()
        gt_mask_stack = gt_mask_stack.astype(np.uint8)
    
    # Till now, prepare predictor, training_set stack, (Validation_set stack), gt_mask stack should be prepared and env set up for just once
    #pdb.set_trace()
    
    env = Prompt2AdaptAll(ori_images_stack = img_stack, 
                         gt_mask_stack = gt_mask_stack, 
                         predictor = predictor, 
                         device = device, 
                         mode = args.training_sample_selection,
                         args = args)
    
    #pdb.set_trace()

    
    #observation, info = env.reset(seed=42)
    
    #action = env.action_space.sample()
    
    #observation, reward, terminated, truncated, info = env.step(action)
    
    #check_env(env)
    
    #pdb.set_trace()
    
    avg_reward, avg_length = run_random_agent(env, num_episodes=1000)
    
    print(env._best_policy_list)
    
    print("Test 20 best policies' performance on validation set")
    
    mode = "val"
    
    if mode == 'train':
        ann_file = open(train_txt, "r")
    elif mode == 'val':
        ann_file = open(val_txt, "r")
    else:
        ann_file = open(val_txt, "r")
    content = ann_file.read()
    imgs_list = content.splitlines()

    #pdb.set_trace()
    img_stack = np.zeros((len(imgs_list),1024,1024,3))
    gt_mask_stack = np.zeros((len(imgs_list),1024,1024))

    for i in range(len(imgs_list)):
        
        img_name = imgs_list[i].split(".")[0]
        img_path = os.path.join(img_dir, img_name + ".jpg")
        img_path_png = os.path.join(img_dir, img_name + ".png")
        label_path = os.path.join(label_dir, img_name + ".jpg")
        label_path_png = os.path.join(label_dir, img_name + ".png")
        #label = img_loader(label_path, "L")
        
        #gt_masks_tensor = torch.from_numpy(np.array(label)).float() / 255.0
        #gt_masks_tensor = gt_masks_tensor.unsqueeze(0).to(device)

        img = cv2.imread(img_path)
        if img is None:
            img = cv2.imread(img_path_png)
        img = torch.from_numpy(img)
        img = img.permute(2,0,1)
        img_resize = transform(img)
        img_stack[i] = img_resize.numpy().transpose(1,2,0)
        img_stack = img_stack.astype(np.uint8)
        
        gt_mask = cv2.imread(label_path, cv2.IMREAD_GRAYSCALE)
        if gt_mask is None:
            gt_mask = cv2.imread(label_path_png, cv2.IMREAD_GRAYSCALE)
        gt_mask = torch.from_numpy(gt_mask)
        gt_mask_resize = transform(gt_mask.unsqueeze(0))
        gt_mask_stack[i] = gt_mask_resize.squeeze().numpy()
        gt_mask_stack = gt_mask_stack.astype(np.uint8)
    

    policy_list = env._best_policy_list
    validation_performance = []
    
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
    print(env._best_mIoU_list)
    
    pdb.set_trace()
    
    '''
    
    max_index, max_value = max(enumerate(validation_performance), key=lambda pair: pair[1])
    
    best_validation_policy = policy_list[max_index]
    
    best_validation_performance = max_value
    
    print("Best policy on validation is " + str(best_validation_policy) + " with " + str(best_validation_performance) + " mIoU")
    
    print("Start distillation")
    
    device = torch.device("cuda")
    
    DataPairList = []
    for i in range(img_stack.shape[0]):
        DataPair = {}
        imgA_path = "Pix2PixDataPair/" + args.exp_name + str(i) + ".jpg"
        imgA = img_stack[i]
        #imgA = cv2.resize(imgA, (256, 256))
        imgA = cv2.cvtColor(imgA, cv2.COLOR_BGR2RGB)
        imgA = np.float32(imgA) / 255.
        imgA = torch.from_numpy(imgA).permute(2, 0, 1)
        inputA = imgA.unsqueeze(0)
        inputA = inputA.to(device)
        DataPair["A"] = inputA
        DataPair["A_paths"] = imgA_path
        #cv2.imwrite(imgA_path, img_stack[i])
        
        obs = Policy(args, img_stack[i], best_validation_policy)
        imgB_path = "Pix2PixDataPair/" + args.exp_name + str(i) + ".png"
        imgB = obs
        #imgB = cv2.resize(imgB, (256, 256))
        imgB = cv2.cvtColor(imgB, cv2.COLOR_BGR2RGB)
        imgB = np.float32(imgB) / 255.
        imgB = torch.from_numpy(imgB).permute(2, 0, 1)
        inputB = imgB.unsqueeze(0)
        inputB = inputB.to(device)
        DataPair["B"] = inputB
        DataPair["B_paths"] = imgB_path
        #cv2.imwrite(imgB_path, obs)
        
        DataPairList.append(DataPair)
        
    opt = argparse.Namespace(
        batch_size=1,
        beta1=0.5,
        checkpoints_dir='./Pix2Pix_checkpoints',
        continue_train=False,
        crop_size=256,
        dataroot='./base/',
        dataset_mode='aligned',
        direction='AtoB',
        display_env='main',
        display_freq=400,
        display_id=1,
        display_ncols=4,
        display_port=8097,
        display_server='http://localhost',
        display_winsize=256,
        epoch='latest',
        epoch_count=1,
        gan_mode='vanilla',
        gpu_ids=[0],
        init_gain=0.02,
        init_type='normal',
        input_nc=3,
        isTrain=True,
        lambda_L1=100.0,
        load_iter=0,
        load_size=256,
        lr=0.0002,
        lr_decay_iters=50,
        lr_policy='linear',
        max_dataset_size=float('inf'),
        model='pix2pix',
        n_epochs=100,
        n_epochs_decay=100,
        n_layers_D=3,
        name='Pix2Pix_' + args.exp_name,
        ndf=64,
        netD='basic',
        netG='unet_256',
        ngf=64,
        no_dropout=False,
        no_flip=False,
        no_html=False,
        norm='batch',
        num_threads=4,
        output_nc=3,
        phase='train',
        pool_size=0,
        preprocess = None, #preprocess='resize_and_crop',
        print_freq=100,
        save_by_iter=False,
        save_epoch_freq=50,
        save_latest_freq=5000,
        serial_batches=False,
        suffix='',
        update_html_freq=1000,
        use_wandb=False,
        verbose=False,
        wandb_project_name='CycleGAN-and-pix2pix'
    )
    
    P2PModel = Pix2PixModel(opt)
    
    P2PModel.setup(opt)
    
    #P2PModel = P2PModel.to(device)
    
    for i in range(200):
    
        for DP in DataPairList:

            P2PModel.set_input(DP)

            P2PModel.optimize_parameters()
        
        print("Finish Pix2Pix training epoch " + str(i))
        
    #pdb.set_trace()
    
    if not os.path.exists('./Pix2Pix_checkpoints/' + 'Pix2Pix_' + args.exp_name):
        os.makedirs('./Pix2Pix_checkpoints/' + 'Pix2Pix_' + args.exp_name)
        
    P2PModel.save_networks('latest')
    
    P2PModel.eval()
    
    
    save_distill_path = './Pix2Pix_results/' + 'Pix2Pix_' + args.exp_name
    
    if not os.path.exists(save_distill_path):
        os.makedirs(save_distill_path)
    
    num = 0
    
    for DP in DataPairList:
        
        P2PModel.set_input(DP)
        P2PModel.test()
        
        visuals = P2PModel.get_current_visuals()
        
        realA = visuals["real_A"]
        realA = torch.clamp(realA, 0, 1).cpu().detach().permute(0, 2, 3, 1).squeeze(0).numpy()
        realA = cv2.cvtColor(realA, cv2.COLOR_RGB2BGR)
        realA = img_as_ubyte(realA)
        cv2.imwrite(save_distill_path + "/img_real_A_" + str(num) + ".jpg", realA)
            
        fakeB = visuals["fake_B"]
        fakeB = torch.clamp(fakeB, 0, 1).cpu().detach().permute(0, 2, 3, 1).squeeze(0).numpy()
        fakeB = cv2.cvtColor(fakeB, cv2.COLOR_RGB2BGR)
        fakeB = img_as_ubyte(fakeB)
        cv2.imwrite(save_distill_path + "/img_fake_B_" + str(num) + ".jpg", fakeB)
            
        realB = visuals["real_B"]
        realB = torch.clamp(realB, 0, 1).cpu().detach().permute(0, 2, 3, 1).squeeze(0).numpy()
        realB = cv2.cvtColor(realB, cv2.COLOR_RGB2BGR)
        realB = img_as_ubyte(realB)
        cv2.imwrite(save_distill_path + "/img_real_B_" + str(num) + ".jpg", realB)
        num = num + 1

    pdb.set_trace()

    del model # remove to demonstrate saving and loading

    model = RecurrentPPO.load(model_name)

    obs, info = env.reset()
    
    rewards_list = []
    info_list = []
    for _ in range(100):
        obs, info = env.reset()
        action, _states = model.predict(obs)
        obs, rewards, terminated, truncated, info = env.step(action)
        rewards_list.append(rewards)
        info_list.append(info)
    
    
    print("mean mIoU = ", np.mean(rewards_list))
    
    ###################################
    '''
    
if __name__ == '__main__':
    args = get_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)

    main(args)