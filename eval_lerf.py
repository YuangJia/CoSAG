#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import numpy as np
import torch
import os
import random
from tqdm import tqdm
import time
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
from pathlib import Path
import cv2
import logging

from eval.openclip_encoder import OpenCLIPNetwork
from scene import Scene
import eval.colormaps as colormaps
import json
import glob
from collections import defaultdict
from typing import Dict, Union
import sys
sys.path.append("eval")
from eval.utils import smooth, colormap_saving, vis_mask_save, polygon_to_mask, stack_mask, show_result
import numpy as np
from utils.vq_utils import get_weights_and_indices

import torch.nn.functional as F

import pdb

from sklearn.decomposition import PCA

def visualize_sem_feat(feature_map, save_path):
    """
    将高维特征图 (H, W, C) 通过 PCA 降维到 RGB (H, W, 3) 进行可视化
    """
    H, W, C = feature_map.shape
    # 展平
    feat_flat = feature_map.reshape(-1, C).cpu().numpy()
    
    # 简单的归一化
    # feat_flat = feat_flat / (np.linalg.norm(feat_flat, axis=1, keepdims=True) + 1e-9)

    # PCA 降维
    try:
        pca = PCA(n_components=3)
        feat_pca = pca.fit_transform(feat_flat)
        
        # 归一化到 0-255
        feat_min = feat_pca.min(axis=0)
        feat_max = feat_pca.max(axis=0)
        feat_rgb = (feat_pca - feat_min) / (feat_max - feat_min + 1e-9)
        feat_rgb = (feat_rgb * 255).astype(np.uint8)
        
        feat_img = feat_rgb.reshape(H, W, 3)
        cv2.imwrite(str(save_path), feat_img)
    except Exception as e:
        print(f"PCA Visualization failed: {e}")

def get_logger(name, log_file=None, log_level=logging.INFO, file_mode='w'):
    logger = logging.getLogger(name)
    stream_handler = logging.StreamHandler()
    handlers = [stream_handler]

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, file_mode)
        handlers.append(file_handler)

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    for handler in handlers:
        handler.setFormatter(formatter)
        handler.setLevel(log_level)
        logger.addHandler(handler)
    logger.setLevel(log_level)
    return logger

def eval_gt_lerfdata(json_folder: Union[str, Path] = None, ouput_path: Path = None) -> Dict:
    """
    organise lerf's gt annotations
    gt format:
        file name: frame_xxxxx.json
        file content: labelme format
    return:
        gt_ann: dict()
            keys: str(int(idx))
            values: dict()
                keys: str(label)
                values: dict() which contain 'bboxes' and 'mask'
    """
    gt_json_paths = sorted(glob.glob(os.path.join(str(json_folder), 'frame_*.json')))
    img_paths = sorted(glob.glob(os.path.join(str(json_folder), 'frame_*.jpg')))
    gt_ann = {}
    for js_path in gt_json_paths:
        img_ann = defaultdict(dict)
        with open(js_path, 'r') as f:
            gt_data = json.load(f)
        
        h, w = gt_data['info']['height'], gt_data['info']['width']
        idx = int(gt_data['info']['name'].split('_')[-1].split('.jpg')[0]) - 1 
        for prompt_data in gt_data["objects"]:
            label = prompt_data['category']
            box = np.asarray(prompt_data['bbox']).reshape(-1)           # x1y1x2y2
            mask = polygon_to_mask((h, w), prompt_data['segmentation'])
            if img_ann[label].get('mask', None) is not None:
                mask = stack_mask(img_ann[label]['mask'], mask)
                img_ann[label]['bboxes'] = np.concatenate(
                    [img_ann[label]['bboxes'].reshape(-1, 4), box.reshape(-1, 4)], axis=0)
            else:
                img_ann[label]['bboxes'] = box
            img_ann[label]['mask'] = mask
            
            # # save for visulsization
            save_path = ouput_path / 'gt' / gt_data['info']['name'].split('.jpg')[0] / f'{label}.jpg'
            save_path.parent.mkdir(exist_ok=True, parents=True)
            vis_mask_save(mask, save_path)
        gt_ann[f'{idx}'] = img_ann

    return gt_ann, (h, w), img_paths

def smooth_cuda(mask_pred:torch.Tensor):
    scale = 7
    avg_pool = torch.nn.AvgPool2d(kernel_size=scale, stride=1, padding=3, count_include_pad=False).to(mask_pred.device)
    avg_filtered = avg_pool(mask_pred.float().unsqueeze(0).unsqueeze(0))
    mask = (avg_filtered > 0.5).type(torch.uint8).squeeze(0).squeeze(0)
    return mask

def segmentation_process_cuda(sem_map:torch.tensor, clip_model, thresh, img_ann, prompts):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    valid_map = clip_model.get_max_across_quick(sem_map)
    n_head, n_prompt, h, w = valid_map.shape

    # positive prompts
    chosen_iou_list, chosen_lvl_list = [], []
    iou_all = {}
    for k in range(n_prompt):
        iou_lvl = torch.zeros(n_head).to(device)
        mask_lvl = torch.zeros((n_head, h, w)).to(device)
        for i in range(n_head):
            scale = 29
            avg_pool = torch.nn.AvgPool2d(kernel_size=scale, stride=1, padding=14, count_include_pad=False).to(device)
            avg_filtered = avg_pool(valid_map[i][k].unsqueeze(0).unsqueeze(0))
            valid_map[i][k] = 0.5 * (avg_filtered.squeeze(0).squeeze(0) + valid_map[i][k])
            
            # truncate the heatmap into mask
            output = valid_map[i][k]
            output = output - torch.min(output)
            output = output / (torch.max(output) + 1e-9)
            output = output * (1.0 - (-1.0)) + (-1.0)
            output = torch.clip(output, 0, 1)

            mask_pred = (output > thresh).type(torch.uint8)
            mask_pred = smooth_cuda(mask_pred)
            mask_lvl[i] = mask_pred
            mask_gt = torch.from_numpy(img_ann[prompts[k]]['mask'].astype(np.uint8)).to(device)

            # calculate iou
            intersection = torch.sum(torch.logical_and(mask_gt, mask_pred))
            union = torch.sum(torch.logical_or(mask_gt, mask_pred))
            iou = torch.sum(intersection) / torch.sum(union)
            iou_lvl[i] = iou

        iou_all[prompts[k]] = iou_lvl.tolist()
        score_lvl = torch.zeros((n_head,), device=valid_map.device)
        for i in range(n_head):
            score = valid_map[i, k].max()
            score_lvl[i] = score
        chosen_lvl = torch.argmax(score_lvl)
        
        chosen_iou_list.append(iou_lvl[chosen_lvl].cpu().numpy().item())
        chosen_lvl_list.append(chosen_lvl.cpu().numpy().item())

    return chosen_iou_list, chosen_lvl_list

def localization_process_cuda(sem_map:torch.tensor, clip_model, img_ann):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    valid_map = clip_model.get_max_across_quick(sem_map)
    n_head, n_prompt, h, w = valid_map.shape
    
    # positive prompts
    select_level, scores_all = {}, {}
    acc_num = 0
    positives = list(img_ann.keys())
    for k in range(n_prompt):
        select_output = valid_map[:, k]
        scale = 29
        avg_pool = torch.nn.AvgPool2d(kernel_size=scale, stride=1, padding=14, count_include_pad=False).to(device)
        avg_filtered = avg_pool(select_output.unsqueeze(1)).squeeze(1)
        
        score_lvl = torch.zeros((n_head,))
        coord_lvl = []
        for i in range(n_head):
            score = avg_filtered[i].max()
            coord = torch.nonzero((avg_filtered[i] == score).type(torch.uint8))
            score_lvl[i] = score
            coord_lvl.append(coord)

        selec_head = torch.argmax(score_lvl)
        coord_final = coord_lvl[selec_head]

        scores_all[positives[k]] = score_lvl.tolist()
        select_level[positives[k]] = selec_head.item()
        
        for box in img_ann[positives[k]]['bboxes'].reshape(-1, 4):
            flag = 0
            x1, y1, x2, y2 = box
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)
            for cord_list in coord_final:
                if (cord_list[1] >= x_min and cord_list[1] <= x_max and 
                    cord_list[0] >= y_min and cord_list[0] <= y_max):
                    acc_num += 1
                    flag = 1
                    break
            if flag != 0:
                break
    return acc_num

def render_language_feature_map(gaussians:GaussianModel, view, pipeline, background, args, language_weights_eval=None):
    with torch.no_grad():
        output = render(view, gaussians, pipeline, background, args,is_train=False,language_weights_eval=language_weights_eval)
        language_feature_weight_map = output['language_feature_weight_map']
        language_feature_map = gaussians.compute_final_feature_map(language_feature_weight_map)

    return language_feature_map

# original
def render_language_feature_map_quick(gaussians:GaussianModel, view, pipeline, background, args):
    with torch.no_grad():
        output = render(view, gaussians, pipeline, background, args)
        language_feature_weight_map = output['language_feature_weight_map']
        D, H, W = language_feature_weight_map.shape
        language_feature_weight_map = language_feature_weight_map.view(3, 64, H, W).view(3, 64, H*W)  # l=3,k=64,n=H*W
        # language_feature_weight_map = language_feature_weight_map.view(1, 64, H, W).view(1, 64, H*W) 
        language_codebooks = gaussians._language_feature_codebooks.permute(0, 2, 1) # (l,d,k), l=3,d=512,k=64
        language_feature_map = torch.einsum('ldk,lkn->ldn', language_codebooks, language_feature_weight_map).view(3, 512, H, W) # (3,512,H,W)
        language_feature_map = language_feature_map / (language_feature_map.norm(dim=1, keepdim=True) + 1e-10)

    return language_feature_map


def evaluate(dataset:ModelParams, pipeline:PipelineParams, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    colormap_options = colormaps.ColormapOptions(
        colormap="turbo",
        normalize=True,
        colormap_min=-1.0,
        colormap_max=1.0,
    )
    # load test data
    gt_ann, image_shape, image_paths = eval_gt_lerfdata(Path(args.json_folder), Path(args.output_path))
    eval_index_list = [int(idx) for idx in list(gt_ann.keys())]
    clip_model = OpenCLIPNetwork(device)

    chosen_iou_all, chosen_lvl_list = [], []
    acc_num = 0

    for i, idx in enumerate(tqdm(eval_index_list)):
        rgb_img = cv2.imread(image_paths[i])[..., ::-1]
        rgb_img = (rgb_img / 255.0).astype(np.float32)
        rgb_img = torch.from_numpy(rgb_img).to(device)

        image_name = Path(args.output_path) / f'{idx+1:0>5}'
        image_name.mkdir(exist_ok=True, parents=True)
        img_ann = gt_ann[f'{idx}']
        clip_model.set_positives(list(img_ann.keys()))
        sem_feat = []
        # eval_level = [0]
        eval_level = [1]
        # eval_level = [2]
        # eval_level = [0,1,2]
        for level_idx in eval_level:
            # restore gaussian model
            dataset.model_path = args.ckpt_paths[level_idx]
            gaussians = GaussianModel(dataset.sh_degree)
            scene = Scene(dataset, gaussians, shuffle=False)
            views = scene.getTrainCameras()
            print(f"total training views: {len(views)}")
            view = views[idx]
            bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
            background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
            checkpoint = os.path.join(args.ckpt_paths[level_idx], f'chkpnt{args.checkpoint}.pth')
            (model_params, first_iter) = torch.load(checkpoint)
            gaussians.restore(model_params, args, mode='test')
            anchor_num = len(gaussians._anchor_xyz)
            print(f"gaussians anchor num:{anchor_num}")
            anchor_idx = gaussians._gaussian_to_anchor_index
            g_main_feat = gaussians._anchor_main_feat[anchor_idx]
            g_residual_feat = gaussians._anchor_residual_feat[anchor_idx]
            language_weights_eval = gaussians.semantic_decoder(g_main_feat,g_residual_feat)
            torch.cuda.synchronize()
            start_time = time.time()
            language_feature_image = render_language_feature_map(gaussians, view, pipeline, background, args, language_weights_eval)
            torch.cuda.synchronize()
            end_time = time.time()
            print(f"渲染耗时: {end_time - start_time:.4f} seconds")
            language_feature_image = language_feature_image / (language_feature_image.norm(dim=0, keepdim=True) + 1e-10)
            language_feature_image = language_feature_image.detach()
            language_feature_image = language_feature_image.permute(1, 2, 0)
            save_idx = idx + 1
            pca_save_path = args.output_path + f"feat_pca_{save_idx}_{level_idx}_{args.checkpoint}.png"
            visualize_sem_feat(language_feature_image, pca_save_path)
            print(f"Saved PCA visualization to {pca_save_path}")
            sem_feat.append(language_feature_image)

        restored_feat = torch.stack(sem_feat, dim=0)
        img_ann = gt_ann[f'{idx}']
        clip_model.set_positives(list(img_ann.keys()))
        
        c_iou_list, c_lvl = segmentation_process_cuda(restored_feat, clip_model, args.mask_thresh, img_ann, list(img_ann.keys()))
        chosen_iou_all.extend(c_iou_list)
        chosen_lvl_list.extend(c_lvl)
        acc_num_img = localization_process_cuda(restored_feat, clip_model, img_ann)
        acc_num += acc_num_img

    logger.info(f'checkpoint: {eval_level}')
    logger.info(f'checkpoint: {args.checkpoint}')
    mean_iou_chosen = sum(chosen_iou_all) / len(chosen_iou_all)
    logger.info(f'trunc thresh: {args.mask_thresh}')
    logger.info(f"iou chosen: {mean_iou_chosen:.4f}")
    logger.info(f"chosen_lvl: \n{chosen_lvl_list}")

    # localization acc
    total_bboxes = 0
    for img_ann in gt_ann.values():
        total_bboxes += len(list(img_ann.keys()))
    acc = acc_num / total_bboxes
    logger.info("Localization accuracy: " + f'{acc:.4f}')

    return

def evaluate_withoutgt(dataset: ModelParams, pipeline: PipelineParams, args, 
                        sample_ratio=0.05, pca_batch_size=5):
    """
    sample_ratio: 每帧用于fit PCA的像素比例，0.05表示5%
    pca_batch_size: IncrementalPCA每次fit的帧数
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    eval_level = [2]
    level_idx = eval_level[0]
    
    # 加载模型
    dataset.model_path = args.ckpt_paths[level_idx]
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, shuffle=False)
    views = scene.getTrainCameras()
    print(f"total training views: {len(views)}")
    
    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    checkpoint = os.path.join(args.ckpt_paths[level_idx], f'chkpnt{args.checkpoint}.pth')
    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, args, mode='test')
    
    anchor_idx = gaussians._gaussian_to_anchor_index
    g_main_feat = gaussians._anchor_main_feat[anchor_idx]
    g_residual_feat = gaussians._anchor_residual_feat[anchor_idx]
    language_weights_eval = gaussians.semantic_decoder(g_main_feat, g_residual_feat)
    
    # ----------------------------------------------------------------
    # 第一步：用IncrementalPCA + 随机采样 fit全局PCA
    # ----------------------------------------------------------------
    print("第一步：IncrementalPCA fit全局特征分布...")
    from sklearn.decomposition import IncrementalPCA
    ipca = IncrementalPCA(n_components=3)
    
    batch_feats = []
    for idx, view in enumerate(tqdm(views, desc="PCA fit")):
        with torch.no_grad():
            language_feature_image = render_language_feature_map(
                gaussians, view, pipeline, background, args, language_weights_eval
            )
            language_feature_image = language_feature_image / (
                language_feature_image.norm(dim=0, keepdim=True) + 1e-10
            )
            # (C, H, W) -> (H*W, C)
            C, H, W = language_feature_image.shape
            feat_flat = language_feature_image.permute(1, 2, 0).reshape(-1, C)
            
            # 随机采样部分像素
            n_pixels = feat_flat.shape[0]
            n_sample = max(int(n_pixels * sample_ratio), 100)
            sample_idx = torch.randperm(n_pixels)[:n_sample]
            feat_sampled = feat_flat[sample_idx].cpu().numpy()
            batch_feats.append(feat_sampled)
        
        # 每pca_batch_size帧fit一次
        if len(batch_feats) >= pca_batch_size or idx == len(views) - 1:
            batch_np = np.concatenate(batch_feats, axis=0)
            # IncrementalPCA要求样本数 >= n_components
            if batch_np.shape[0] >= 3:
                ipca.partial_fit(batch_np)
            batch_feats = []
    
    print("PCA fit完成")
    
    # 计算全局min/max（再过一遍，但只采样）
    print("计算全局归一化范围...")
    global_min = np.full(3, np.inf)
    global_max = np.full(3, -np.inf)
    
    for idx, view in enumerate(tqdm(views, desc="计算归一化")):
        with torch.no_grad():
            language_feature_image = render_language_feature_map(
                gaussians, view, pipeline, background, args, language_weights_eval
            )
            language_feature_image = language_feature_image / (
                language_feature_image.norm(dim=0, keepdim=True) + 1e-10
            )
            C, H, W = language_feature_image.shape
            feat_flat = language_feature_image.permute(1, 2, 0).reshape(-1, C).cpu().numpy()
            
            # 采样后transform
            n_pixels = feat_flat.shape[0]
            n_sample = max(int(n_pixels * sample_ratio), 100)
            sample_idx_np = np.random.choice(n_pixels, n_sample, replace=False)
            feat_pca = ipca.transform(feat_flat[sample_idx_np])
            
            global_min = np.minimum(global_min, feat_pca.min(axis=0))
            global_max = np.maximum(global_max, feat_pca.max(axis=0))
    
    print(f"全局归一化范围: min={global_min}, max={global_max}")
    
    # ----------------------------------------------------------------
    # 第三步：逐帧transform并保存，不缓存特征
    # ----------------------------------------------------------------
    print("第三步：逐帧渲染并保存PCA可视化...")
    save_dir = Path(args.output_path) / "pca_frames"
    save_dir.mkdir(exist_ok=True, parents=True)
    
    for idx, view in enumerate(tqdm(views, desc="保存PCA图")):
        with torch.no_grad():
            language_feature_image = render_language_feature_map(
                gaussians, view, pipeline, background, args, language_weights_eval
            )
            language_feature_image = language_feature_image / (
                language_feature_image.norm(dim=0, keepdim=True) + 1e-10
            )
            C, H, W = language_feature_image.shape
            feat_flat = language_feature_image.permute(1, 2, 0).reshape(-1, C).cpu().numpy()
        
        feat_pca = ipca.transform(feat_flat)  # (H*W, 3)
        feat_rgb = (feat_pca - global_min) / (global_max - global_min + 1e-9)
        feat_rgb = np.clip(feat_rgb, 0, 1)
        feat_rgb = (feat_rgb * 255).astype(np.uint8)
        feat_img = feat_rgb.reshape(H, W, 3)
        
        save_path = save_dir / f"frame_{idx+1:0>5}.png"
        cv2.imwrite(str(save_path), feat_img)
    
    print(f"所有帧PCA可视化已保存至: {save_dir}")

def seed_everything(seed_value):
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    os.environ['PYTHONHASHSEED'] = str(seed_value)
    
    if torch.cuda.is_available(): 
        torch.cuda.manual_seed(seed_value)
        torch.cuda.manual_seed_all(seed_value)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True

if __name__ == "__main__":
    seed_num = 42
    seed_everything(seed_num)
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    #------------------------------------------------------------
    # arguments for gaussian model
    parser.add_argument("--ckpt_root_path", default='output', type=str)
    parser.add_argument("--include_feature", action="store_true")
    parser.add_argument("--quick_render", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    #------------------------------------------------------------
    #------------------------------------------------------------
    # arguments for evaluation and output
    parser.add_argument("--dataset_name", type=str, default=None)
    parser.add_argument("--index", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--json_folder", type=str, default=None)
    parser.add_argument("--mask_thresh", type=float, default=0.4)
    parser.add_argument("--checkpoint", type=int, default=10000)
    parser.add_argument("--topk", type=int, default=1)
    parser.add_argument("--num_components_main", type=int, default=32)
    parser.add_argument("--num_components_residual", type=int, default=16)
    #------------------------------------------------------------

    args = get_combined_args(parser)
    args.ckpt_paths = [os.path.join(args.ckpt_root_path, args.dataset_name + f"_{args.index}_{level}") for level in [1, 2, 3]]
    args.output_path = os.path.join(args.output_dir, args.dataset_name + f"_{args.index}")
    args.json_folder = os.path.join(args.json_folder, args.dataset_name)
    
    os.makedirs(args.output_path, exist_ok=True)
    # NOTE logger
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    os.makedirs(args.output_path, exist_ok=True)
    log_file = os.path.join(args.output_path, f'{timestamp}.log')
    logger = get_logger(f'{args.dataset_name}', log_file=log_file, log_level=logging.INFO)
    
    safe_state(args.quiet)
    print(args)
    with torch.no_grad():
        evaluate_withoutgt(model.extract(args), pipeline.extract(args), args)
        # evaluate(model.extract(args), pipeline.extract(args), args)


# def evaluate_quick(dataset:ModelParams, pipeline:PipelineParams, args):
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     colormap_options = colormaps.ColormapOptions(
#         colormap="turbo",
#         normalize=True,
#         colormap_min=-1.0,
#         colormap_max=1.0,
#     )
#     # load test data
#     gt_ann, image_shape, image_paths = eval_gt_lerfdata(Path(args.json_folder), Path(args.output_path))
#     eval_index_list = [int(idx) for idx in list(gt_ann.keys())]
#     clip_model = OpenCLIPNetwork(device)

#     chosen_iou_all, chosen_lvl_list = [], []
#     acc_num = 0

#     for i, idx in enumerate(tqdm(eval_index_list)):
#         rgb_img = cv2.imread(image_paths[i])[..., ::-1]
#         rgb_img = (rgb_img / 255.0).astype(np.float32)
#         rgb_img = torch.from_numpy(rgb_img).to(device)

#         image_name = Path(args.output_path) / f'{idx+1:0>5}'
#         image_name.mkdir(exist_ok=True, parents=True)

#         sem_feat = []
#         language_feature_weights = []
#         language_feature_indices = []
#         language_feature_codebooks = []
#         combined_gaussians = GaussianModel(dataset.sh_degree)
#         dataset.model_path = args.ckpt_paths[0]
#         scene = Scene(dataset, combined_gaussians, shuffle=False)
#         views = scene.getTrainCameras()
#         view = views[idx]
#         checkpoint = os.path.join(args.ckpt_paths[0], f'chkpnt{args.checkpoint}.pth')
#         (model_params, first_iter) = torch.load(checkpoint)
#         combined_gaussians.restore(model_params, args, mode='test')
#         img_ann = gt_ann[f'{idx}']
#         clip_model.set_positives(list(img_ann.keys()))
#         bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
#         background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
#         # for level_idx in range(3):
#         for level_idx in range(3):
#             # restore gaussian model
#             gaussians = GaussianModel(dataset.sh_degree)
#             checkpoint = os.path.join(args.ckpt_paths[level_idx], f'chkpnt{args.checkpoint}.pth')
#             (model_params, first_iter) = torch.load(checkpoint)
#             gaussians.restore(model_params, args, mode='test')
#             language_feature_codebooks.append(gaussians._language_feature_codebooks.view(-1, 512))
#             weights, indices = get_weights_and_indices(gaussians._language_feature_logits, 4)
#             language_feature_weights.append(weights)
#             language_feature_indices.append(indices + int(level_idx * gaussians._language_feature_codebooks.shape[1]))

#         language_feature_codebooks = torch.stack(language_feature_codebooks, dim=0)
#         language_feature_weights = torch.cat(language_feature_weights, dim=1)
#         language_feature_indices = torch.cat(language_feature_indices, dim=1)
#         combined_gaussians._language_feature_codebooks = language_feature_codebooks
#         combined_gaussians._language_feature_weights = language_feature_weights
#         combined_gaussians._language_feature_indices = torch.from_numpy(language_feature_indices.detach().cpu().numpy()).to(combined_gaussians._language_feature_weights.device)
#         # print(f"language_feature_codebooks.shape:{language_feature_codebooks.shape}")
#         # pdb.set_trace()
#         language_feature_image = render_language_feature_map_quick(combined_gaussians, view, pipeline, background, args)
#         restored_feat = language_feature_image.permute(0, 2, 3, 1) # # (3,512,H,W) -> (3,H,W,512)
#         c_iou_list, c_lvl = segmentation_process_cuda(restored_feat, clip_model, args.mask_thresh, img_ann, list(img_ann.keys()))
#         chosen_iou_all.extend(c_iou_list)
#         chosen_lvl_list.extend(c_lvl)
#         acc_num_img = localization_process_cuda(restored_feat, clip_model, img_ann)
#         acc_num += acc_num_img

#     logger.info(f'checkpoint: {args.checkpoint}')
#     mean_iou_chosen = sum(chosen_iou_all) / len(chosen_iou_all)
#     logger.info(f'trunc thresh: {args.mask_thresh}')
#     logger.info(f"iou chosen: {mean_iou_chosen:.4f}")
#     logger.info(f"chosen_lvl: \n{chosen_lvl_list}")

#     # localization acc
#     total_bboxes = 0
#     for img_ann in gt_ann.values():
#         total_bboxes += len(list(img_ann.keys()))
#     acc = acc_num / total_bboxes
#     logger.info("Localization accuracy: " + f'{acc:.4f}')

#     return