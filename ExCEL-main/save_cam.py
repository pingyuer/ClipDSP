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
parser.add_argument("--lr", default=1e-4, type=float)
# parser.add_argument("--lr", default=0, type=float)
parser.add_argument("--warmup_lr", default=1e-6, type=float)
parser.add_argument("--wt_decay", default=1e-2, type=float)
parser.add_argument("--betas", default=(0.9, 0.999))
parser.add_argument("--power", default=1, type=float)
parser.add_argument("--local_rank", default=0, type=int)
parser.add_argument("--num_workers", default=10, type=int)
parser.add_argument("--model_path", default='/home/labcv/dyj_WSSS/exp6.7/ExCEL-main/used_for_test/checkpoints/model_iter_30000.pth', type=str)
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

    model, param_groups = build_network(args)
    model.load_state_dict(torch.load('/home/labcv/dyj_WSSS/exp6.7/ExCEL-main/used_for_test/checkpoints/model_iter_34000.pth'),strict=False)
    model.to(device)
    par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
    resnet = Net_feature()
    resnet.load_state_dict(torch.load('./res50_seg.pth'))
    resnet.cuda()
    resnet.eval()


    val_dataset = voc.VOC12SegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split='train',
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


    proto_save_dir = './proto'
    cluster_result_dir = osp.join(proto_save_dir, 'cluster_result')

    cluster_centers = torch.load(osp.join(cluster_result_dir,'class_ceneters'+'.pt'))
    cluster_centers = {k: v.cuda() for k, v in cluster_centers.items()}

    cluster_context = torch.load(osp.join(cluster_result_dir,'class_context' + '.pt'))
    cluster_context = {k: v.cuda() for k, v in cluster_context.items()}

    # 基本配置
    num_classes = 20
    num_fixed = 20       # 固定原型数量
    num_learnable = 0    # 可学习原型数量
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


    # 最终结果
    cluster_centers = centers_tensor  # [20, 25, 2048]
    cluster_context = context_tensor  # [20, 25, 2048]



    tab_results = build_validation_pt(model=model,resnet = resnet,cluster_centers=cluster_centers,cluster_context=cluster_context,par=par, val_loader=val_loader,args=args)
    print("\n" + tab_results)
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
    args.fig_output_dir ='./multi_stage'
    args.excel_cam_out_dir = os.path.join(args.fig_output_dir,'excel_cam')
    args.pt_cam_out_dir = os.path.join(args.fig_output_dir,'excel_pt_cam')
    args.excel_mask_out_dir = os.path.join(args.fig_output_dir,'excel_pm')
    args.ref_gradcam_dir= os.path.join(args.fig_output_dir,'ref_gradcam')
    args.ref_ptcam_dir= os.path.join(args.fig_output_dir,'ref_ptcamgrad')
    args.pt_mask_out_dir = os.path.join(args.fig_output_dir,'pt_excel_pm')
    os.makedirs(args.excel_cam_out_dir, exist_ok=True)
    os.makedirs(args.pt_cam_out_dir, exist_ok=True)
    os.makedirs(args.excel_mask_out_dir, exist_ok=True)
    os.makedirs(args.pt_mask_out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.pred_dir, exist_ok=True)
    os.makedirs(args.tb_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.ref_ptcam_dir, exist_ok=True)
    os.makedirs(args.ref_gradcam_dir, exist_ok=True)

    setup_seed(args.seed)
    train(args=args)