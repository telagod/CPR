"""
Knowledge Distillation for CPR: DenseNet201 Teacher -> MobileNetV3 Student

Distills the feature representations from a trained DenseNet201 CPR model
to a lightweight MobileNetV3 student, enabling accuracy recovery after
model compression.

Usage:
    python distill.py --teacher-checkpoint weights/baseline/{category}.pth \
                      --sub-categories bottle cable ...
"""
from itertools import chain
from pprint import pformat
from tqdm import tqdm, trange
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from dataset import DATASET_INFOS, CPRDataset, InfiniteSampler
from models import create_model, MODEL_INFOS, CPR
from test import test
from utils import fix_seeds, save_dependencies_files
from loguru import logger


class DistillationLoss(nn.Module):
    """Combined loss: task loss + feature distillation + output distillation."""
    
    def __init__(self, alpha_task=1.0, alpha_feat=1.0, alpha_out=2.0, temperature=4.0):
        super().__init__()
        self.alpha_task = alpha_task
        self.alpha_feat = alpha_feat  
        self.alpha_out = alpha_out
        self.temperature = temperature
    
    def feature_distill_loss(self, student_feats, teacher_feats):
        """L2 loss between normalized feature maps (handles different dims via projection)."""
        loss = 0.0
        for sf, tf in zip(student_feats, teacher_feats):
            # Resize spatial dims if different
            if sf.shape[2:] != tf.shape[2:]:
                tf = F.interpolate(tf, size=sf.shape[2:], mode='bilinear', align_corners=False)
            # Normalize both
            sf_norm = F.normalize(sf, p=2, dim=1)
            tf_norm = F.normalize(tf, p=2, dim=1)
            # If channel dims differ, just compare spatial cosine patterns
            if sf.shape[1] != tf.shape[1]:
                # Use Gram matrix similarity
                sf_gram = torch.bmm(sf_norm.flatten(2), sf_norm.flatten(2).transpose(1, 2))
                tf_gram = torch.bmm(tf_norm.flatten(2), tf_norm.flatten(2).transpose(1, 2))
                loss += F.mse_loss(sf_gram, tf_gram)
            else:
                loss += F.mse_loss(sf_norm, tf_norm)
        return loss / len(student_feats)
    
    def output_distill_loss(self, student_feats, teacher_feats):
        """Cosine similarity distillation on LRB output features."""
        loss = 0.0
        for sf, tf in zip(student_feats, teacher_feats):
            if sf.shape[2:] != tf.shape[2:]:
                tf = F.interpolate(tf, size=sf.shape[2:], mode='bilinear', align_corners=False)
            # Project teacher to student dim if needed
            if sf.shape[1] != tf.shape[1]:
                # Soft target: normalize and compare norms pattern
                sf_norm = torch.norm(sf, p=2, dim=1, keepdim=True)
                tf_norm = torch.norm(tf, p=2, dim=1, keepdim=True)
                loss += F.mse_loss(sf_norm / (sf_norm.mean() + 1e-8), 
                                    tf_norm / (tf_norm.mean() + 1e-8))
            else:
                # Direct cosine distillation
                cos_sim = F.cosine_similarity(sf, tf, dim=1)
                loss += (1 - cos_sim).mean()
        return loss / len(student_feats)


def get_args_parser():
    parser = argparse.ArgumentParser()
    # Data
    parser.add_argument("-dn", "--dataset-name", type=str, default="mvtec")
    parser.add_argument("-ss", "--scales", type=int, nargs="+", default=[4, 8])
    parser.add_argument("-kn", "--k-nearest", type=int, default=10)
    parser.add_argument("-r", "--resize", type=int, default=320)
    parser.add_argument("-rd", "--retrieval-dir", type=str, required=True)
    parser.add_argument("-dd", "--data-dir", type=str, required=True)
    parser.add_argument("--sub-categories", type=str, nargs="+", default=None)
    parser.add_argument("-rs", "--region-sizes", type=int, nargs="+", default=[3, 1])
    parser.add_argument("--T", type=int, default=512)
    # Teacher
    parser.add_argument("--teacher-model", type=str, default="DenseNet")
    parser.add_argument("--teacher-checkpoint", type=str, required=True,
                       help="Path with {category} placeholder, e.g. log/baseline/{category}/40000.pth")
    parser.add_argument("--teacher-dim", type=int, default=384)
    parser.add_argument("--teacher-resize", type=int, default=320)
    # Student
    parser.add_argument("--student-model", type=str, default="MobileNetV3")
    parser.add_argument("--student-dim", type=int, default=128)
    parser.add_argument("--student-resize", type=int, default=256)
    parser.add_argument("--lightweight-lrb", action="store_true", default=True)
    # Training
    parser.add_argument("-bs", "--batch-size", type=int, default=32)
    parser.add_argument("-lr", "--learning-rate", type=float, default=1e-3)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--warmup-steps", type=int, default=2000)
    parser.add_argument("--hard-ratio", type=float, default=0.5)
    # Distillation weights
    parser.add_argument("--alpha-task", type=float, default=1.0)
    parser.add_argument("--alpha-feat", type=float, default=0.5)
    parser.add_argument("--alpha-out", type=float, default=1.0)
    # Output
    parser.add_argument("-lp", "--log-path", type=str, default="log/distill")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--test-per-steps", type=int, default=5000)
    return parser


def main(args):
    logger.remove()
    logger.add(lambda msg: tqdm.write(msg, end=""), colorize=True)
    os.makedirs(args.log_path, exist_ok=True)
    logger.add(os.path.join(args.log_path, 'runtime.log'), mode='w')
    logger.info(f'Distillation args:\n{pformat(vars(args))}')
    
    all_categories = DATASET_INFOS[args.dataset_name][0]
    sub_categories = all_categories if args.sub_categories is None else args.sub_categories
    
    teacher_info = MODEL_INFOS[args.teacher_model]
    student_info = MODEL_INFOS[args.student_model]
    teacher_layers = [teacher_info['layers'][teacher_info['scales'].index(s)] for s in args.scales]
    student_layers = [student_info['layers'][student_info['scales'].index(s)] for s in args.scales]
    
    from train import ContrastiveLoss, train_one_step
    
    for sub_category in sub_categories:
        logger.info(f'=== Distilling {sub_category} ===')
        fix_seeds(66)
        
        # Create teacher (frozen)
        teacher = create_model(args.teacher_model, teacher_layers, 
                              input_size=args.teacher_resize, output_dim=args.teacher_dim,
                              lightweight_lrb=False).cuda().eval()
        teacher.requires_grad_(False)
        
        # Load teacher weights
        ckpt_path = args.teacher_checkpoint.format(category=sub_category)
        if os.path.exists(ckpt_path):
            teacher.load_state_dict(torch.load(ckpt_path, map_location='cuda'), strict=False)
            logger.info(f'Loaded teacher: {ckpt_path}')
        else:
            logger.warning(f'Teacher checkpoint not found: {ckpt_path}, using pretrained backbone only')
        
        # Create student (trainable)
        student = create_model(args.student_model, student_layers,
                              input_size=args.student_resize, output_dim=args.student_dim,
                              lightweight_lrb=args.lightweight_lrb).cuda().train()
        
        trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
        logger.info(f'Student trainable params: {trainable/1e6:.3f}M')
        
        # Dataset (use student resize for input)
        # We need the retrieval dir to match the student's backbone
        student_ret_dir = args.retrieval_dir
        dataset = CPRDataset(args.dataset_name, sub_category, args.student_resize,
                           args.data_dir, args.scales, args.region_sizes, 
                           student_ret_dir, None)
        
        dataloader = DataLoader(dataset, batch_size=args.batch_size,
                               sampler=InfiniteSampler(dataset),
                               num_workers=args.num_workers, pin_memory=True)
        
        optimizer = torch.optim.AdamW(student.parameters(), lr=args.learning_rate, weight_decay=1e-2)
        warmup = LinearLR(optimizer, start_factor=0.01, total_iters=args.warmup_steps)
        cosine = CosineAnnealingLR(optimizer, T_max=args.steps - args.warmup_steps, eta_min=1e-6)
        scheduler = SequentialLR(optimizer, [warmup, cosine], milestones=[args.warmup_steps])
        
        task_loss_fn = ContrastiveLoss(exponent=3, hard_ratio=args.hard_ratio).cuda()
        distill_loss_fn = DistillationLoss(args.alpha_task, args.alpha_feat, args.alpha_out)
        
        dataloader_iter = iter(dataloader)
        
        for step in trange(1, args.steps + 1, leave=False, desc=f'{sub_category} distill'):
            batch = [x.cuda() for x in next(dataloader_iter)]
            img = batch[0]
            
            # Student forward
            student_features, student_ori = student(torch.cat([img, batch[1]]))
            s_feat, s_ret_feat = list(zip(*[torch.chunk(f, 2, 0) for f in student_features]))
            s_ori, s_ret_ori = list(zip(*[torch.chunk(f, 2, 0) for f in student_ori]))
            
            # Teacher forward (with possibly different resize)
            with torch.no_grad():
                if args.teacher_resize != args.student_resize:
                    t_input = F.interpolate(torch.cat([img, batch[1]]), 
                                           size=(args.teacher_resize, args.teacher_resize),
                                           mode='bilinear', align_corners=False)
                else:
                    t_input = torch.cat([img, batch[1]])
                teacher_features, teacher_ori = teacher(t_input)
                t_feat, t_ret_feat = list(zip(*[torch.chunk(f, 2, 0) for f in teacher_features]))
            
            # Task loss (same as original training)
            task_loss_d = train_one_step(student, batch, task_loss_fn)
            task_loss = task_loss_d['loss']
            
            # Distillation loss  
            feat_loss = distill_loss_fn.feature_distill_loss(list(s_feat), list(t_feat))
            out_loss = distill_loss_fn.output_distill_loss(list(s_feat), list(t_feat))
            
            total_loss = (args.alpha_task * task_loss + 
                         args.alpha_feat * feat_loss + 
                         args.alpha_out * out_loss)
            
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            scheduler.step()
            
            if step % args.test_per_steps == 0 or step == args.steps:
                ret = test(student, dataset.train_fns, dataset.test_fns, 
                          dataset.retrieval_result, dataset.foreground_result,
                          args.student_resize, args.region_sizes, dataset.root_dir,
                          args.k_nearest, args.T)
                save_dir = os.path.join(args.log_path, sub_category)
                os.makedirs(save_dir, exist_ok=True)
                torch.save(student.state_dict(), os.path.join(save_dir, f'{step:05d}.pth'))
                logger.info(f'[{step}] {sub_category}: {" ".join([f"{k}: {v:.4f}" for k, v in ret.items()])}')
                logger.info(f'  losses: task={task_loss.item():.4f} feat={feat_loss.item():.4f} out={out_loss.item():.4f}')
                student.train()
        
        del teacher, student
        torch.cuda.empty_cache()


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    main(args)
