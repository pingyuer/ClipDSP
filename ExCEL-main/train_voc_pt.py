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
from engine import build_network, build_optimizer, build_validation_pt
from utils.affutils import refine_cams_with_aff_pt, refine_cams_with_bkg_weclip_pt
from model.losses import get_seg_loss, get_aff_loss
from utils.camutils import cams_to_affinity_label, get_mask_by_radius, lam_to_label, cure_attr_map
from utils import imutils
from utils.PAR import PAR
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
parser.add_argument("--w_diver", default=0.1, type=float)

### training utils
parser.add_argument("--max_iters", default=30000, type=int)
parser.add_argument("--log_iters", default=200, type=int)
parser.add_argument("--eval_iters", default=2000, type=int)
parser.add_argument("--warmup_iters", default=50, type=int)

### cam utils
parser.add_argument("--high_thre", default=0.7, type=float)
parser.add_argument("--low_thre", default=0.25, type=float)
parser.add_argument("--bkg_thre", default=0.5, type=float)
parser.add_argument("--cam_scales", default=(1.0, 0.5, 0.75, 1.5))
parser.add_argument("--pt_scales", default=[1.0])
parser.add_argument("--ignore_index", default=255, type=int)
parser.add_argument("--pooling", default='gmp', type=str)
### log utils
parser.add_argument("--pretrained", default=True, type=bool)
parser.add_argument("--save_ckpt", default=True, action="store_true")
parser.add_argument("--tensorboard", default=True, type=bool)
parser.add_argument("--seed", default=1145, type=int)
parser.add_argument("--work_dir", default="w_outputs", type=str)
parser.add_argument("--log_tag", default="train_voc", type=str)

### dataset utils
parser.add_argument("--data_folder", default='../VOC2012/', type=str)
parser.add_argument("--list_folder", default='datasets/voc', type=str)
parser.add_argument("--num_classes", default=21, type=int)
parser.add_argument("--crop_size", default=320, type=int)
parser.add_argument("--train_set", default="train_aug", type=str)
parser.add_argument("--val_set", default="train", type=str)
parser.add_argument("--spg", default=4, type=int)

### optimizer utils
parser.add_argument("--optimizer", default='PolyWarmupAdamW', type=str)
# parser.add_argument("--lr", default=1e-4, type=float)
parser.add_argument("--lr", default=0, type=float)
parser.add_argument("--warmup_lr", default=1e-6, type=float)
parser.add_argument("--wt_decay", default=1e-2, type=float)
parser.add_argument("--betas", default=(0.9, 0.999))
parser.add_argument("--power", default=1, type=float)
parser.add_argument("--local_rank", default=0, type=int)
parser.add_argument("--num_workers", default=10, type=int)

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train(args=None):

    if args.tensorboard:
        tb_logger = SummaryWriter(log_dir=args.tb_dir)
    else:
        tb_logger = None

    time0 = datetime.datetime.now().replace(microsecond=0)
    device = torch.device('cuda')

    model, param_groups = build_network(args)
    model.to(device)
    par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
    resnet = Net_feature()
    resnet.load_state_dict(torch.load('./res50_seg.pth'))
    resnet.cuda()
    resnet.eval()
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
        split='val',
        stage='val',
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
    proto_save_dir = './proto'
    cluster_result_dir = osp.join(proto_save_dir, 'cluster_result')

    cluster_centers = torch.load(osp.join(cluster_result_dir,'class_ceneters'+'.pt'))
    cluster_centers = {k: v.cuda() for k, v in cluster_centers.items()}

    cluster_context = torch.load(osp.join(cluster_result_dir,'class_context' + '.pt'))
    cluster_context = {k: v.cuda() for k, v in cluster_context.items()}

    # 基本配置
    num_classes = 20
    num_fixed = 20       # 固定原型数量
    num_learnable = 10    # 可学习原型数量
    num_prototypes = num_fixed + num_learnable
    feat_dim = 2048

    # 初始化 Tensor [20, 25, 2048]
    centers_tensor = torch.zeros((num_classes, num_prototypes, feat_dim), device='cuda')
    context_tensor = torch.zeros((num_classes, num_fixed, feat_dim), device='cuda')

    # 遍历每个类，填入前20个 + 随机初始化5个
    for class_id in range(num_classes):
        fixed_proto = cluster_centers[class_id]       # [20, 2048]
        bg_proto = cluster_context[class_id]          # [20, 2048]

        centers_tensor[class_id, :num_fixed] = fixed_proto
        context_tensor[class_id, :num_fixed] = bg_proto

        # 使用前20个中随机选5个进行初始化
        rand_indices = torch.randint(0, num_fixed, (num_learnable,))
        centers_tensor[class_id, num_fixed:] = fixed_proto[rand_indices]
        # context_tensor[class_id, num_fixed:] = bg_proto[rand_indices]

    # 最终结果
    cluster_centers = centers_tensor  # [20, 25, 2048]
    cluster_context = context_tensor  # [20, 25, 2048]


    train_loader_iter = iter(train_loader)
    avg_meter = AverageMeter()

    optim = build_optimizer(args, param_groups)
    logging.info('\nOptimizer: \n%s' % optim)
    tab_results = build_validation_pt(model=model,resnet = resnet,cluster_centers=cluster_centers,cluster_context=cluster_context,par=par, val_loader=val_loader,)
    logging.info("\n" + tab_results)
    for n_iter in range(args.max_iters):
        global_step = n_iter + 1
        try:
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)
        except:
            train_loader_iter = iter(train_loader)
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)
        if n_iter>14000:
            for param_group in optim.param_groups[2:3]:
                param_group['lr'] = 0.0
        aff_pseudos = []
        pt_pseudos = []
        inputs = inputs.to(device, non_blocking=True)
        inputs_denorm = imutils.denormalize_img2(inputs.clone())
        cls_labels = cls_labels.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs)
        feature_batch=[]
        one_batch_list = []
        for i, img_name in enumerate(name):
            cam_one_pic_list = []
            img_i = inputs[i]
            cls_label_i = cls_labels[i]
            flip_img = inputs.flip(-1)
            features = []
            
            combined_input = torch.cat([inputs, flip_img], dim=0)
            
            label_list = torch.nonzero(cls_label_i, as_tuple=False).squeeze(-1).tolist()
            with torch.no_grad():
                for sca in args.pt_scales:
                    scaled_input = F.interpolate(combined_input, scale_factor=sca, mode='bilinear', align_corners=False)
                    # print(scaled_input.shape)
                    feature = resnet(scaled_input,cls_label_i)
                    features.append((feature[0] + feature[1].flip(-1)))
                    if sca ==1:
                        feature_sca1 = (feature[0] + feature[1].flip(-1))/2
                        feature_batch.append(feature_sca1)
            
            for idx, label in enumerate(label_list):
                lpcam = get_lpcam_voc(img_i,label,features,cluster_centers,cluster_context).detach()
                cam_one_pic_list.append(lpcam)
            cam_one_pic = torch.stack(cam_one_pic_list,dim=1).squeeze(0)
            one_batch_list.append(cam_one_pic)
        if n_iter >= 14000:#之前14000 最好
            attr_maps_raw = cure_attr_map(model, inputs, ex_feats=fts_diver)
    
        for i, attr_map in enumerate(attr_maps_raw):
            cls_label = cls_labels[i]

            attn_weight = attn_weights[:, i, ...]
            seg_attn = attn_pred[i, ...].unsqueeze(0) if n_iter >= 14000 else None #之前14000最好
            refined_attr_maps, refined_pt_maps,cls_lst = refine_cams_with_aff_pt(attr_map,one_batch_list[i], attn_weight, cls_label, size=inputs.shape[2:], seg_attn=seg_attn, caa_thre=0.79)
            attr_aff_labels, _,pt_cam_labels,_ = refine_cams_with_bkg_weclip_pt(refined_attr_maps,refined_pt_maps,inputs_denorm[i], cls_lst, par, size=inputs.shape[2:])
            cam_mask = one_batch_list[i]
            bg_score = torch.pow(1 - torch.max(cam_mask, dim=0, keepdims=True)[0], 1).cuda()
            cam_mask = torch.cat([bg_score, cam_mask], dim=0).cuda()
            # cam_mask = torch.argmax(cam_mask,dim=0)
            present_ids = torch.where(cls_label == 1)[0]    # 取出前景类的全局ID，如 tensor([2, 3])
            argmax_idx = cam_mask.argmax(dim=0)              # 每个像素属于哪个通道（0是背景）

            # 构造从局部通道索引 → 全局类别ID的映射
            map_local2global = torch.empty(len(present_ids) + 1, dtype=torch.long, device=cam_mask.device)
            map_local2global[0] = 0                          # 背景类设为0（或255）
            map_local2global[1:] = present_ids +1              # cam[1:] 分别对应 present_ids

            # 映射出最终的全局类别分割掩码
            cam_mask = map_local2global[argmax_idx]  # shape = [H, W]
            pt_cam_labels_resized = F.interpolate(
            pt_cam_labels.unsqueeze(0).float(),  # → shape = [1, 1, 320, 320]
            size=(20, 20),
            mode='nearest'  # 对标签图，必须用 nearest，不能用 bilinear 等
           ).squeeze(0).long().squeeze(0)
            feature_map = feature_batch[i]
            aff_pseudos.append(attr_aff_labels)
            
            pt_pseudos.append(pt_cam_labels)
            # mask_mismatch = (pt_cam_labels_resized != cam_mask).squeeze(0)  # [20, 20]

            # with torch.no_grad():
            #     # 1. 找到所有不一致的像素坐标 (h, w)
            #     mismatch_coords = torch.nonzero(mask_mismatch, as_tuple=False)  # [N, 2]
            #     hs, ws = mismatch_coords[:, 0], mismatch_coords[:, 1]           # [N]

            #     # 2. 获取每个位置的标签和值
            #     mismatch_class_ids = pt_cam_labels_resized[hs, ws]              # [N], 全局类别 ID
            #     mismatch_feats = feature_map[:, hs, ws].T                       # [N, 2048]

            #     # 3. 遍历每个不重复的前景类
            #     unique_class_ids = mismatch_class_ids.unique()

            #     for cls_id in unique_class_ids:
            #         cls_id_int = int(cls_id.item())
            #         if cls_id_int == 0:
            #             continue  # 跳过背景类

            #         # 当前类的 mask 和特征
            #         cls_mask = (mismatch_class_ids == cls_id_int)
            #         cls_feats = mismatch_feats[cls_mask]  # [M, 2048]

            #         if cls_feats.size(0) == 0:
            #             continue  # 没有该类特征就跳过

            #         # === 新增：计算该类所有 mismatch 特征的平均 ===
            #         avg_feat = cls_feats.mean(dim=0)  # [2048]

            #         # 当前类的所有原型（固定+可学习）
            #         proto_block = cluster_centers[cls_id_int - 1]       # [25, 2048]
            #         # proto_block_bg = cluster_context[cls_id_int - 1]    # [25, 2048]

            #         # 可学习原型（只用后5个）
            #         learnable_proto_block = proto_block[20:]            # [5, 2048]
            #         # learnable_proto_block_bg = proto_block_bg[20:]      # [5, 2048]

            #         # 计算 cosine similarity（前景）
            #         cos_sim = F.cosine_similarity(
            #             learnable_proto_block, avg_feat.unsqueeze(0), dim=1  # [5]
            #         )
            #         # cos_sim_bg = F.cosine_similarity(
            #         #     learnable_proto_block_bg, avg_feat.unsqueeze(0), dim=1  # [5]
            #         # )

            #         # print(f'class {cls_id_int} | fg_sim:', cos_sim, 'sum:', torch.sum(cos_sim))
            #         # print(f'class {cls_id_int} | bg_sim:', cos_sim_bg, 'sum:', torch.sum(cos_sim_bg))

            #         # 找到与 avg_feat 最相近的一个 learnable 原型（相对索引 0~4）
            #         best_proto_idx = int(torch.argmax(cos_sim).item())
            #         # best_proto_idx_bg = int(torch.argmax(cos_sim_bg).item())
            #         # 转为全局原型索引（+20）
            #         proto_idx_global = best_proto_idx + 20
            #         # proto_idx_global_bg = best_proto_idx_bg + 20
            #         # 执行 EMA 更新：仅更新 learnable 原型
            #         cluster_centers[cls_id_int - 1, proto_idx_global] = (
            #             0.98 * cluster_centers[cls_id_int - 1, proto_idx_global] +
            #             0.02 * avg_feat
            #         )
                    # cluster_context[cls_id_int - 1, proto_idx_global_bg] = (
                    #     1.01 * cluster_context[cls_id_int - 1, proto_idx_global_bg] -
                    #     0.01 * avg_feat
                    # )
            # mask_mismatch = (pt_cam_labels_resized != cam_mask).squeeze(0)  # [20, 20]

            # with torch.no_grad():
            #     # 1. 找到所有不一致的像素坐标 (h, w)
            #     mismatch_coords = torch.nonzero(mask_mismatch, as_tuple=False)  # [N, 2]
            #     hs, ws = mismatch_coords[:, 0], mismatch_coords[:, 1]           # [N]

            #     # 2. 获取每个 mismatch 位置的伪标签和特征
            #     mismatch_class_ids = pt_cam_labels_resized[hs, ws]              # [N], 全局类 ID
            #     mismatch_feats = feature_map[:, hs, ws].T                       # [N, 2048]

            #     # 3. 遍历每个不重复的前景类
            #     unique_class_ids = mismatch_class_ids.unique()

            #     for cls_id in unique_class_ids:
            #         cls_id_int = int(cls_id.item())
            #         if cls_id_int == 0:
            #             continue  # 跳过背景类

            #         # 当前类的 mask 和对应特征
            #         cls_mask = (mismatch_class_ids == cls_id_int)
            #         cls_feats = mismatch_feats[cls_mask]  # [M, 2048]

            #         if cls_feats.shape[0] == 0:
            #             continue  # 没有特征就跳过

            #         # === 新增：计算该类所有 mismatch 特征的平均 ===
            #         avg_feat = cls_feats.mean(dim=0)  # [2048]

            #         # 当前类的原型 block：[20, 2048]
            #         proto_block = cluster_centers[cls_id_int - 1]  # [20, 2048]
            #         proto_block_bg = cluster_context[cls_id_int - 1] 
            #         # 计算 avg_feat 与每个 prototype 的相似度
            #         cos_sim = F.cosine_similarity(proto_block, avg_feat.unsqueeze(0), dim=1)  # [20]
            #         cos_sim_bg =  F.cosine_similarity(proto_block_bg, avg_feat.unsqueeze(0), dim=1)
            #         print('fg',cos_sim,torch.sum(cos_sim))
            #         print('bg',cos_sim_bg,torch.sum(cos_sim_bg))
            #         # 找出最相近 prototype
            #         best_proto_idx = int(torch.argmax(cos_sim).item())

            #         # === 执行 EMA 更新 ===
            #         cluster_centers[cls_id_int - 1, best_proto_idx] = (
            #             0.99 * cluster_centers[cls_id_int - 1, best_proto_idx] +
            #             0.01 * avg_feat
            #         )           
            with torch.no_grad():
                # 1. 获取所有位置的类别标签和特征
                class_map = pt_cam_labels_resized.squeeze(0)          # [20, 20]
                all_feats = feature_map.permute(1, 2, 0).reshape(-1, 2048)  # [400, 2048]
                all_class_ids = class_map.flatten()                   # [400]

                # 2. 获取图像中出现过的所有非背景类别
                unique_class_ids = all_class_ids.unique()

                for cls_id in unique_class_ids:
                    cls_id_int = int(cls_id.item())
                    if cls_id_int == 0:
                        continue  # 跳过背景类（背景没有可学习原型）

                    # 3. 提取该类的所有特征
                    cls_mask = (all_class_ids == cls_id_int)          # [400]
                    cls_feats = all_feats[cls_mask]                   # [M, 2048]

                    if cls_feats.size(0) == 0:
                        continue

                    # 4. 计算该类的特征均值
                    avg_feat = cls_feats.mean(dim=0)                  # [2048]

                    # 5. 提取 learnable 原型（第 20~24 个）
                    # print(cluster_centers.shape)
                    learnable_proto_block = cluster_centers[cls_id_int-1, 20:]  # [5, 2048]

                    # 6. 计算相似度并选择最相近的 learnable 原型
                    cos_sim = F.cosine_similarity(learnable_proto_block, avg_feat.unsqueeze(0), dim=1)  # [5]
                    best_proto_idx = int(torch.argmax(cos_sim).item()) + 20  # 加 20 得到全局索引

                    # 7. 执行 EMA 更新（只更新可学习原型）
                    cluster_centers[cls_id_int-1, best_proto_idx] = (
                        0.97 * cluster_centers[cls_id_int-1, best_proto_idx] +
                        0.03 * avg_feat
                    )
        aff_pseudos = torch.cat(aff_pseudos, dim=0)
        pt_pseudos = torch.cat(pt_pseudos, dim=0)
        
        segs = F.interpolate(segs, size=aff_pseudos.shape[1:], mode='bilinear', align_corners=False)
        seg_loss = get_seg_loss(segs, aff_pseudos.type(torch.long), ignore_index=args.ignore_index)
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
            tab_results = build_validation_pt(model=model,resnet = resnet,cluster_centers=cluster_centers,cluster_context=cluster_context,par=par, val_loader=val_loader,)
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