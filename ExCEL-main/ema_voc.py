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
from utils.camutils import cure_attr_map
from utils import imutils
from utils.PAR import PAR
from torch.utils.tensorboard import SummaryWriter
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
parser.add_argument("--eval_iters", default=1000, type=int)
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
# 参数略去，与之前相同，可自行填入...（保持不变）

# setup_seed 保持不变
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train(args=None):
    device = torch.device('cuda')
    model, _ = build_network(args)
    model.to(device)
    par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
    resnet = Net_feature()
    resnet.load_state_dict(torch.load('./res50_seg.pth'))
    resnet.cuda().eval()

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

    cluster_centers = {k: v.cuda() for k, v in torch.load(osp.join(cluster_result_dir,'class_ceneters.pt')).items()}
    cluster_context = {k: v.cuda() for k, v in torch.load(osp.join(cluster_result_dir,'class_context.pt')).items()}

    num_classes, num_prototypes, feat_dim = 20, 20, 2048
    cluster_centers_tensor = torch.stack([cluster_centers[i] for i in range(num_classes)], dim=0)
    cluster_context_tensor = torch.stack([cluster_context[i] for i in range(num_classes)], dim=0)
    cluster_centers = cluster_centers_tensor
    cluster_context = cluster_context_tensor

    train_loader_iter = iter(train_loader)

    for n_iter in range(args.max_iters):
        try:
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)
        except:
            train_loader_iter = iter(train_loader)
            name, inputs, cls_labels, img_box, labels = next(train_loader_iter)

        inputs = inputs.to(device)
        cls_labels = cls_labels.to(device)
        inputs_denorm = imutils.denormalize_img2(inputs.clone())

        segs, fts_diver, attr_maps_raw, attn_weights, attn_pred = model(inputs)
        feature_batch = []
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
                    feature = resnet(scaled_input, cls_label_i)
                    features.append((feature[0] + feature[1].flip(-1)))
                    if sca == 1:
                        feature_batch.append((feature[0] + feature[1].flip(-1)) / 2)

            for label in label_list:
                lpcam = get_lpcam_voc(img_i, label, features, cluster_centers, cluster_context).detach()
                cam_one_pic_list.append(lpcam)
            one_batch_list.append(torch.stack(cam_one_pic_list, dim=1).squeeze(0))

        if n_iter >= 14000:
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

            present_ids = torch.where(cls_label == 1)[0]
            argmax_idx = cam_mask.argmax(dim=0)
            map_local2global = torch.empty(len(present_ids) + 1, dtype=torch.long, device=cam_mask.device)
            map_local2global[0] = 0
            map_local2global[1:] = present_ids + 1
            cam_mask = map_local2global[argmax_idx]

            pt_cam_labels_resized = F.interpolate(
                pt_cam_labels.unsqueeze(0).float(), size=(20, 20), mode='nearest'
            ).squeeze(0).long().squeeze(0)

            feature_map = feature_batch[i]

            with torch.no_grad():
                class_map = pt_cam_labels_resized.squeeze(0)          # [20, 20]
                all_feats = feature_map.permute(1, 2, 0).reshape(-1, 2048)  # [400, 2048]
                all_class_ids = class_map.flatten()                   # [400]

                unique_class_ids = all_class_ids.unique()

                for cls_id in unique_class_ids:
                    cls_id_int = int(cls_id.item())
                    if cls_id_int == 0:
                        continue

                    cls_mask = (all_class_ids == cls_id_int)
                    cls_feats = all_feats[cls_mask]
                    if cls_feats.size(0) == 0:
                        continue

                    avg_feat = cls_feats.mean(dim=0)
                    proto_block_fg = cluster_centers[cls_id_int - 1]
                    proto_block_bg = cluster_context[cls_id_int - 1]
                    cos_sim_fg = F.cosine_similarity(proto_block_fg, avg_feat.unsqueeze(0), dim=1)
                    cos_sim_bg = F.cosine_similarity(proto_block_bg, avg_feat.unsqueeze(0), dim=1)
                    print(f'class {cls_id_int} foreground similarity:', cos_sim_fg, torch.sum(cos_sim_fg))
                    print(f'class {cls_id_int} background similarity:', cos_sim_bg, torch.sum(cos_sim_bg))

                    best_proto_idx = int(torch.argmax(cos_sim_fg).item())
                    cluster_centers[cls_id_int - 1, best_proto_idx] = (
                        0.99 * cluster_centers[cls_id_int - 1, best_proto_idx] +
                        0.01 * avg_feat
                    )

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