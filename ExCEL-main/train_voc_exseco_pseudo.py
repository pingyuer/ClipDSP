import argparse
import datetime
import logging
import os
import random
import sys
sys.path.append("./")
import numpy as np
import torch
import torch.nn.functional as F
from datasets import voc
from torch.utils.data import DataLoader
from utils.pyutils import AverageMeter, cal_eta, setup_logger
from utils.tbutils import make_grid_image, make_grid_label
from engine import build_network,build_network_pseudo, build_optimizer, build_validation_pt,build_validation_seco,build_network_seco,load_checkpoint_flex
from utils.affutils import refine_cams_with_aff_pt, refine_cams_with_bkg_weclip_pt,refine_cams_with_aff_seco
from model.losses import get_seg_loss, get_aff_loss,get_ent_seg_loss
from utils.camutils import cams_to_affinity_label, get_mask_by_radius, lam_to_label, cure_attr_map
from utils import imutils
from utils.PAR import PAR
from utils.seco.utils.camutils import cam_to_label,multi_scale_cam2
from torch.utils.tensorboard import SummaryWriter
import tqdm
from model.resnet.resnet50_seg import Net_feature
from model.model_excel_pt import get_lpcam_voc
import warnings 
import os.path as osp

warnings.filterwarnings('ignore')

parser = argparse.ArgumentParser()

##### Parameter settings
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str)
parser.add_argument("--dataset_name", default="pascal_voc", type=str)
parser.add_argument("--attr_json", default="./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json", type=str)
parser.add_argument("--num_attri", default=112, type=int)
parser.add_argument("--embedding_dim", default=256, type=int)
parser.add_argument("--in_channels", default=768, type=int)
parser.add_argument("--radius", default=8, type=int)

### loss weight
parser.add_argument("--w_seg", default=1.0, type=float)
parser.add_argument("--w_diver", default=0.05, type=float)

### training utils
parser.add_argument("--max_iters", default=30000, type=int)
parser.add_argument("--log_iters", default=200, type=int)
parser.add_argument("--eval_iters", default=2000, type=int)
parser.add_argument("--warmup_iters", default=50, type=int)

### cam utils
parser.add_argument("--high_thre", default=0.7, type=float)
parser.add_argument("--low_thre", default=0.25, type=float)
parser.add_argument("--bkg_thre", default=0.5, type=float)
parser.add_argument("--view_w",default=0.6,type=float)
parser.add_argument("--cam_scales", default=(1.0, 0.5, 0.75, 1.5))
parser.add_argument("--pt_scales", default=[1.0])
parser.add_argument("--ignore_index", default=255, type=int)
parser.add_argument("--pooling", default='gmp', type=str)
parser.add_argument("--th", default=0.7, type=float)
parser.add_argument("--gamma", default=2.0, type=float)
### log utils
parser.add_argument("--pretrained", default=True, type=bool)
parser.add_argument("--save_ckpt", default=True, action="store_true")
parser.add_argument("--tensorboard", default=True, type=bool)
parser.add_argument("--seed", default=1145, type=int)
parser.add_argument("--work_dir", default="view_w", type=str)
parser.add_argument("--log_tag", default="train_voc", type=str)

### dataset utils
parser.add_argument("--data_folder", default='../VOC2012/', type=str)
parser.add_argument("--list_folder", default='datasets/voc', type=str)
parser.add_argument("--num_classes", default=21, type=int)
parser.add_argument("--crop_size", default=320, type=int)
parser.add_argument("--seco_crop_size",default=448,type=int)
parser.add_argument("--train_set", default="train_aug", type=str)
parser.add_argument("--val_set", default="train", type=str)
parser.add_argument("--spg", default=4, type=int)

### optimizer utils
parser.add_argument("--optimizer", default='PolyWarmupAdamW', type=str)
parser.add_argument("--lr", default=1e-4, type=float)
# parser.add_argument("--lr", default=0, type=float)
parser.add_argument("--warmup_lr", default=1e-6, type=float)
parser.add_argument("--wt_decay", default=1e-2, type=float)
parser.add_argument("--betas", default=(0.9, 0.999))
parser.add_argument("--power", default=1, type=float)
parser.add_argument("--local_rank", default=0, type=int)
parser.add_argument("--num_workers", default=10, type=int)
#seco
parser.add_argument("--seco_aux_layer", default=-3, type=int, help="aux_layer")
parser.add_argument("--seco_pretrained", default=False, type=bool, help="use imagenet pretrained weights")
parser.add_argument("--seco_backbone", default='vit_base_patch16_224', type=str, help="vit_base_patch16_224")
parser.add_argument("--seco_momentum", default=0.999, type=float, help="momentum")
parser.add_argument('--ctc-dim', default=768, type=int, help='embedding dimension')
parser.add_argument('--moco_queue', default=4608, type=int, help='queue size; number of negative samples')
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
import torch
import torch.nn.functional as F

import torch

def compute_multi_view_weights_single2(
    cam, cam2,
    T_h=0.7,      # 熵->可靠度温度
    gamma=2.0,    # 余弦一致性“锋利度”幂
    xi=0.5,       # 分歧保留强度 (xi>=0; xi=0 恢复到原版)
    eps=1e-8
):
    """
    MVCW (geometric-mean + intra-view reliability + cosine agreement)
    + confidence-aware complementarity (minimal change to original).

    Args:
        cam, cam2: (C,H,W) 概率图(建议已对 class 维做 softmax)
        T_h: 熵到可靠度的温度
        gamma: 余弦一致性幂
        xi: 分歧项强度 (xi=0 等价原公式)
        eps: 数值稳定

    Returns:
        w: (1,H,W) in [0,1]
    """

    # ---- 1) 视角内熵与可靠度 ----
    # H = - sum_c p_c log p_c
    H1 = -(cam  * cam.clamp_min(eps).log()).sum(dim=0, keepdim=True)   # (1,H,W)
    H2 = -(cam2 * cam2.clamp_min(eps).log()).sum(dim=0, keepdim=True)  # (1,H,W)

    r_c = torch.exp(-H1 / T_h)  # (1,H,W)
    r_a = torch.exp(-H2 / T_h)  # (1,H,W)

    # ---- 2) 视角间一致性(余弦) ----
    cam_n  = cam  / (cam.norm(p=2, dim=0, keepdim=True)  + eps)        # (C,H,W)
    cam2_n = cam2 / (cam2.norm(p=2, dim=0, keepdim=True) + eps)        # (C,H,W)
    cos_sim = (cam_n * cam2_n).sum(dim=0, keepdim=True)                # (1,H,W), [-1,1]
    cos_sim = cos_sim.clamp(0.0, 1.0)                                  # 概率向量非负，裁剪到 [0,1]
    r_cap   = cos_sim.pow(gamma)                                       # (1,H,W)

    # ---- 3) 置信度感知分歧项 & 增强一致性 ----
    chi  = (1.0 - r_cap) * torch.minimum(r_c, r_a)                     # (1,H,W)
    r_cap_plus = (r_cap + xi * chi).clamp(0.0, 1.0)                    # (1,H,W)

    # ---- 4) 几何平均 + 图内归一化 (保持你的原式形态) ----
    prod = (r_c * r_a * r_cap_plus).clamp_min(eps)                     # (1,H,W)
    w = prod.pow(1.0 / 3.0)
    w = w / (w.max() + eps)
    # print(w.shape)
    # print(w.max())
    # print(w.min())
    return w

def compute_multi_view_weights_single(cam, cam2, T_h=0.7, gamma=2.0, eps=1e-8):
    """
    Multi-view reliability with cosine agreement (no JS, no T_j).
    cam, cam2: (C,H,W), per-pixel probs (softmax along C) recommended.
    Returns: w (1,H,W) in [0,1].
    """

    # ---- 1) intra-view entropies ----
    H1 = -(cam  * cam.clamp_min(eps).log()).sum(dim=0, keepdim=True)  # (1,H,W)
    H2 = -(cam2 * cam2.clamp_min(eps).log()).sum(dim=0, keepdim=True)

    r_c = torch.exp(-H1 / T_h)   # (1,H,W)
    r_a = torch.exp(-H2 / T_h)

    # ---- 2) inter-view agreement via cosine similarity ----

    cam_n  = cam  / (cam.norm(p=2, dim=0, keepdim=True)  + eps)  # (C,1,1) broadcast over H,W
    cam2_n = cam2 / (cam2.norm(p=2, dim=0, keepdim=True) + eps)

    cos_sim = (cam_n * cam2_n).sum(dim=0, keepdim=True)          # (1,H,W), in [-1,1]
    # 概率向量非负，理论上 cos_sim∈[0,1]，为稳妥仍做裁剪：
    cos_sim = cos_sim.clamp(0.0, 1.0)

    # 余弦可靠度：高一致→权重大，gamma 控制“锋利度”（默认 2.0）
    r_cap = cos_sim.pow(gamma)  # (1,H,W)


    w = (r_c * r_a * r_cap).pow(1.0 / 3.0)
    w = w / (w.max() + eps)
    # print(",,,,",w.max(),w.min())
    return w

def train(args=None):

    if args.tensorboard:
        tb_logger = SummaryWriter(log_dir=args.tb_dir)
    else:
        tb_logger = None

    time0 = datetime.datetime.now().replace(microsecond=0)
    device = torch.device('cuda')

    model, param_groups = build_network_pseudo(args)
    model.to(device)
    model_seco, _ = build_network_seco(args)
    model_seco = load_checkpoint_flex(model_seco, './seco_voc.pth', strip_prefix="module.", add_prefix=None, verbose=True)
    model_seco.to(device)
    model_seco.eval()
    par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
    # resnet = Net_feature()
    # resnet.load_state_dict(torch.load('./res50_seg.pth'))
    # resnet.cuda()
    # resnet.eval()
    train_dataset = voc.VOC12ClsDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split=args.train_set,
        stage='train',
        aug=True,
        resize_range=[512, 2048],
        rescale_range=[0.5, 2.0],
        crop_size=args.crop_size,
        img_fliplr=True,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    val_dataset = voc.VOC12SegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split='train',
        stage='train',
        aug=False,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )

    val_loader = DataLoader(val_dataset,
                             batch_size=1,
                             shuffle=False,
                             num_workers=args.num_workers,
                             pin_memory=False,
                             drop_last=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.spg,
        num_workers=args.num_workers,
        pin_memory=False,
        drop_last=True,
        shuffle=True,
        prefetch_factor=4)


    train_loader_iter = iter(train_loader)
    avg_meter = AverageMeter()

    optim = build_optimizer(args, param_groups)
    logging.info('\nOptimizer: \n%s' % optim)
    # tab_results = build_validation_seco(model=model,seco_net= model_seco,par=par, val_loader=val_loader)
    # logging.info("\n" + tab_results)
    tab_results = build_validation_seco(model=model,seco_net= model_seco,par=par, val_loader=val_loader)
    logging.info("\n" + tab_results)
    for n_iter in range(args.max_iters):
        global_step = n_iter + 1
        try:
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)
        except:
            train_loader_iter = iter(train_loader)
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)
        # if n_iter>14000:
        #     for param_group in optim.param_groups[2:3]:
        #         param_group['lr'] = 0.0
        aff_pseudos = []
        pt_pseudos = []
        w_list = []
        inputs = inputs.to(device, non_blocking=True)
        inputs_denorm = imutils.denormalize_img2(inputs.clone())
        cls_labels = cls_labels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        print(cls_labels.dtype)
        print(cls_labels.shape)
        segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs,cls_labels)
        with torch.no_grad():
            seco_cams,_ = multi_scale_cam2(model_seco, inputs=inputs, scales=args.cam_scales)
            seco_cams = F.interpolate(seco_cams,size = [segs.shape[-1],segs.shape[-2]],mode='bilinear', align_corners=False)
            # print(111)
        # feature_batch=[]
        # one_batch_list = []
        # for i, img_name in enumerate(name):
        #     cam_one_pic_list = []
        #     img_i = inputs[i]
        #     cls_label_i = cls_labels[i]
        #     flip_img = inputs.flip(-1)
        #     features = []
            
        #     combined_input = torch.cat([inputs, flip_img], dim=0)
            
        #     label_list = torch.nonzero(cls_label_i, as_tuple=False).squeeze(-1).tolist()
        #     with torch.no_grad():
        #         for sca in args.pt_scales:
        #             scaled_input = F.interpolate(combined_input, scale_factor=sca, mode='bilinear', align_corners=False)
        #             # print(scaled_input.shape)
        #             feature = resnet(scaled_input,cls_label_i)
        #             features.append((feature[0] + feature[1].flip(-1)))
        #             if sca ==1:
        #                 feature_sca1 = (feature[0] + feature[1].flip(-1))/2
        #                 feature_batch.append(feature_sca1)
            
        #     for idx, label in enumerate(label_list):
        #         lpcam = get_lpcam_voc(img_i,label,features,cluster_centers,cluster_context).detach()
        #         cam_one_pic_list.append(lpcam)
        #     cam_one_pic = torch.stack(cam_one_pic_list,dim=1).squeeze(0)
        #     one_batch_list.append(cam_one_pic)
        if n_iter >= 14000:#之前14000 最好
            attr_maps_raw = cure_attr_map(model, inputs, ex_feats=fts_diver)
    
        for i, attr_map in enumerate(attr_maps_raw):
            cls_label = cls_labels[i]

            attn_weight = attn_weights[:, i, ...]
            seg_attn = attn_pred[i, ...].unsqueeze(0) if n_iter >= 14000 else None #之前14000最好
            refined_attr_maps, refined_pt_maps,cls_lst = refine_cams_with_aff_seco(attr_map,seco_cams[i], attn_weight, cls_label, size=inputs.shape[2:], seg_attn=seg_attn, caa_thre=0.79,view_w = args.view_w)
            # print(refined_attr_maps.shape,refined_pt_maps.shape)
            attr_aff_labels, cam,pt_cam_labels,cam2 = refine_cams_with_bkg_weclip_pt(refined_attr_maps,refined_pt_maps,inputs_denorm[i], cls_lst, par, size=inputs.shape[2:])
            # print(cam,cam2.shape)
            cam_softmax =  F.softmax(cam, dim=0)
            cam2_softmax = F.softmax(cam2, dim=0)
            w =  compute_multi_view_weights_single(cam_softmax, cam2_softmax, T_h=args.th, gamma=args.gamma)
            # print(w.shape)

            aff_pseudos.append(attr_aff_labels)
            pt_pseudos.append(pt_cam_labels)
            w_list.append(w)
        aff_pseudos = torch.cat(aff_pseudos, dim=0)
        pt_pseudos = torch.cat(pt_pseudos, dim=0)
        w = torch.cat(w_list,dim = 0)
        # print(w.shape)
        segs = F.interpolate(segs, size=aff_pseudos.shape[1:], mode='bilinear', align_corners=False)
        # seg_loss = get_seg_loss(segs, aff_pseudos.type(torch.long), ignore_index=args.ignore_index)
        seg_loss = get_ent_seg_loss(segs, aff_pseudos.type(torch.long), weight=w, ignore_index=args.ignore_index)
        # seg_loss = get_seg_loss(segs, pt_pseudos.type(torch.long), ignore_index=args.ignore_index)
        seg_pred = torch.argmax(segs.detach(), dim=1)

        mask_size = int(args.crop_size // 16)
        attn_mask = get_mask_by_radius(h=mask_size, w=mask_size, radius=args.radius)
        aff_mask = cams_to_affinity_label(seg_pred, mask=attn_mask) if n_iter >= 18000 else cams_to_affinity_label(aff_pseudos, mask=attn_mask)
        # aff_mask = cams_to_affinity_label(seg_pred, mask=attn_mask) if n_iter >= 18000 else cams_to_affinity_label(pt_pseudos, mask=attn_mask)
        _, diver_pseudo_labels = lam_to_label(attr_maps_raw.permute(0,2,1).reshape(4,20,20,20), cls_labels.cuda(), img_box=None, ignore_mid=False, bkg_thre=args.bkg_thre, high_thre=args.high_thre, low_thre=args.low_thre, ignore_index=args.ignore_index)
        diver_loss, _, _ = get_aff_loss(attn_pred, aff_mask)

        loss = seg_loss + args.w_diver * diver_loss

        avg_meter.add({
            'seg_loss': seg_loss.item(),
            'diver_loss': diver_loss.item(),
        })

        optim.zero_grad()
        loss.backward()
        optim.step()

        if (n_iter + 1) % args.log_iters == 0:
            delta, eta = cal_eta(time0, n_iter + 1, args.max_iters)
            cur_lr = optim.param_groups[0]['lr']
            logging.info("Iter: %d; Elasped: %s; ETA: %s; LR: %.3e; seg_loss: %.4f, diver_loss: %.4f" %
                         (n_iter + 1, delta, eta, cur_lr, avg_meter.pop('seg_loss'), avg_meter.pop('diver_loss')))

            if tb_logger is not None:
                grid_img1, grid_cam1 = make_grid_image(inputs.detach(), attr_maps_raw.detach(), cls_label=cls_labels.detach())
                grid_pseudo_aff = make_grid_label(aff_pseudos.detach())
                grid_pseudo_mid = make_grid_label(diver_pseudo_labels.detach())
                grid_gts = make_grid_label(labels.detach())
                grid_seg_pred = make_grid_label(seg_pred)
                tb_logger.add_image("visual/img1", grid_img1, global_step=global_step)
                tb_logger.add_image("visual/cam1", grid_cam1, global_step=global_step)
                tb_logger.add_image("visual/pseu_aff", grid_pseudo_aff, global_step=global_step)
                tb_logger.add_image("visual/pseu_mid", grid_pseudo_mid, global_step=global_step)
                tb_logger.add_image("visual/seg_gt", grid_gts, global_step=global_step)
                tb_logger.add_image("visual/seg_pred", grid_seg_pred, global_step=global_step)

        if (n_iter + 1) % args.eval_iters == 0:
            ckpt_name = os.path.join(args.ckpt_dir, f"model_iter_{n_iter + 1}.pth")
            logging.info('Validating...')
            if args.save_ckpt:
                torch.save(model.state_dict(), ckpt_name)
            tab_results = build_validation_seco(model=model,seco_net= model_seco,par=par, val_loader=val_loader)
            logging.info("\n" + tab_results)

    return True

if __name__ == "__main__":

    args = parser.parse_args()
    timestamp_1 = "{0:%Y-%m}".format(datetime.datetime.now())
    timestamp_2 = "{0:%d-%H-%M-%S}".format(datetime.datetime.now())
    dataset = os.path.basename(args.list_folder)
    exp_tag = f'{dataset}_{args.log_tag}' if 'debug' in args.log_tag else f'{dataset}_{args.log_tag}_{timestamp_2}'
    args.work_dir = os.path.join(args.work_dir, 'voc', timestamp_1, exp_tag)
    args.ckpt_dir = os.path.join(args.work_dir, "checkpoints")
    args.pred_dir = os.path.join(args.work_dir, "predictions")
    args.tb_dir = os.path.join(args.work_dir, "tensorboards")
    args.log_dir = os.path.join(args.work_dir, "log")

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)
    os.makedirs(args.tb_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    setup_logger(filename=os.path.join(args.log_dir, 'train.log'))
    logging.info('Pytorch version: %s' % torch.__version__)
    logging.info("GPU type: %s" % torch.cuda.get_device_name(0))
    logging.info('\nargs: %s' % args)

    setup_seed(args.seed)
    train(args=args)