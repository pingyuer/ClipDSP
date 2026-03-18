import argparse
import datetime
import logging
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import random
import sys
sys.path.append(".")
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from datasets import voc
from utils.losses import get_aff_loss
from utils import evaluate
from utils.AverageMeter import AverageMeter
from utils.camutils import cams_to_affinity_label
from utils.optimizer import PolyWarmupAdamW
from WeCLIP_model.model_attn_aff_voc_lp import WeCLIP
import time
import os.path as osp
parser = argparse.ArgumentParser()
parser.add_argument("--model_path",default='/home/labcv/dyj_WSSS/exp6.7/WeCLIP/WeCLIPbaseline/checkpoints/2025-06-17-13-46/WeCLIP_model_iter_30000.pth',type=str)
parser.add_argument("--config",
                    default='./configs/voc_attn_reg.yaml',
                    type=str,
                    help="config")
parser.add_argument("--seg_detach", action="store_true", help="detach seg")
parser.add_argument("--work_dir", default=None, type=str, help="work_dir")
parser.add_argument("--radius", default=8, type=int, help="radius")
parser.add_argument("--crop_size", default=320, type=int, help="crop_size")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

def setup_logger(filename='test.log'):
    ## setup logger
    logFormatter = logging.Formatter('%(asctime)s - %(filename)s - %(levelname)s: %(message)s')
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    fHandler = logging.FileHandler(filename, mode='w')
    fHandler.setFormatter(logFormatter)
    logger.addHandler(fHandler)

    cHandler = logging.StreamHandler()
    cHandler.setFormatter(logFormatter)
    logger.addHandler(cHandler)


def cal_eta(time0, cur_iter, total_iter):
    time_now = datetime.datetime.now()
    time_now = time_now.replace(microsecond=0)

    scale = (total_iter-cur_iter) / float(cur_iter)
    delta = (time_now - time0)
    eta = (delta*scale)
    time_fin = time_now + eta
    eta = time_fin.replace(microsecond=0) - time_now
    return str(delta), str(eta)

def build_merged_pseudo(
        pseudo_a: torch.Tensor,          # (B, H, W)  ← pseudo_label
        pseudo_b: torch.Tensor,          # (B, H, W)  ← pseudo_label_lp
        ent_a: torch.Tensor,             # (B, 1, H, W) or (B, H, W) ← entropy_grad
        ent_b: torch.Tensor,             # (B, 1, H, W) or (B, H, W) ← entropy_pt
        ignore_idx: int = 255,
):
    """
    根据熵大小合并两套伪标签：
    1. 两者相同 → 直接取该类
    2. 两者不同 → 取熵较小那一套的类别
    """
    # ---- 预处理形状 ---------------------------------------------------------
    if ent_a.dim() == 4:        # (B,1,H,W) → (B,H,W)
        ent_a = ent_a.squeeze(1)
    if ent_b.dim() == 4:
        ent_b = ent_b.squeeze(1)

    # ---- 逻辑张量 -----------------------------------------------------------
    same_mask   = (pseudo_a == pseudo_b)               # True → 两套一致
    choose_a    = (~same_mask) & (ent_a <  ent_b)      # 不同且 a 的熵小
    choose_b    = (~same_mask) & (ent_a >= ent_b)      # 不同且 b 的熵小或相等

    # ---- 合成标签 -----------------------------------------------------------
    merged = torch.empty_like(pseudo_a)                # (B,H,W)
    merged[same_mask] = pseudo_a[same_mask]            # 任取其一
    merged[choose_a]  = pseudo_a[choose_a]
    merged[choose_b]  = pseudo_b[choose_b]

    # （可选）如果两套伪标签里本来就有 ignore_idx，需要保留下来
    merged[(pseudo_a == ignore_idx) & (pseudo_b == ignore_idx)] = ignore_idx
    return merged


def validate(model=None, data_loader=None, cfg=None,cluster_centers=None,cluster_context=None):

    preds, gts, cams,cams_lp, aff_gts = [], [], [], [],[]
    num = 1
    seg_hist = np.zeros((21, 21))
    cam_hist = np.zeros((21, 21))
    cam_hist_lp = np.zeros((21, 21))
    for _, data in tqdm(enumerate(data_loader),
                        total=len(data_loader), ncols=100, ascii=" >="):
        name, inputs, labels, cls_label = data

        inputs = inputs.cuda()
        labels = labels.cuda()
        cls_label = cls_label.cuda()
        segs, cam,cam_lp, attn_loss = model(inputs,cls_label,cluster_centers,cluster_context, name, 'val',cfg=cfg)

        resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)

        preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
        cams += list(cam.cpu().numpy().astype(np.int16))
        cams_lp += list(cam_lp.cpu().numpy().astype(np.int16))

        cam_hw = cam.squeeze(0).cpu()      # [1, H, W] -> [H, W]
        cam_lp_hw = cam_lp.squeeze(0).cpu()

        torch.save(cam_hw, os.path.join(cfg.clippm_dir, name[0] + '.pt'))
        torch.save(cam_lp_hw, os.path.join(cfg.pt_pm_dir, name[0] + '.pt'))

        gts += list(labels.cpu().numpy().astype(np.int16))

        num+=1

        if num % 1000 ==0:
            seg_hist, seg_score = evaluate.scores(gts, preds, seg_hist)
            cam_hist, cam_score = evaluate.scores(gts, cams, cam_hist)
            cam_hist_lp, cam_score_lp = evaluate.scores(gts, cams_lp, cam_hist_lp)
            preds, gts, cams, cams_lp,aff_gts = [], [], [], [],[]

    seg_hist, seg_score = evaluate.scores(gts, preds, seg_hist)
    cam_hist, cam_score = evaluate.scores(gts, cams, cam_hist)
    cam_hist_lp, cam_score_lp = evaluate.scores(gts, cams_lp, cam_hist_lp)
    model.train()
    return seg_score, cam_score,cam_score_lp




def get_mask_by_radius(h=20, w=20, radius=8):
    hw = h * w
    mask  = np.zeros((hw, hw))
    for i in range(hw):
        _h = i // w
        _w = i % w

        _h0 = max(0, _h - radius)
        _h1 = min(h, _h + radius+1)
        _w0 = max(0, _w - radius)
        _w1 = min(w, _w + radius+1)
        for i1 in range(_h0, _h1):
            for i2 in range(_w0, _w1):
                _i2 = i1 * w + i2
                mask[i, _i2] = 1
                mask[_i2, i] = 1

    return mask



def save(cfg,args):

    num_workers = 10
    
    time0 = datetime.datetime.now()
    time0 = time0.replace(microsecond=0)
    

    val_dataset = voc.VOC12SegDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split='train',
        stage='val',
        aug=False,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    )


    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=num_workers,
                            pin_memory=False,
                            drop_last=False)

    WeCLIP_model = WeCLIP(
        num_classes=cfg.dataset.num_classes,
        clip_model=cfg.clip_init.clip_pretrain_path,
        embedding_dim=cfg.clip_init.embedding_dim,
        in_channels=cfg.clip_init.in_channels,
        dataset_root_path=cfg.dataset.root_dir,
        device='cuda'
    )
    WeCLIP_model.load_state_dict(torch.load(args.model_path, map_location="cpu"),strict=False)
    logging.info('\nNetwork config: \n%s'%(WeCLIP_model))
    # WeCLIP_model.load_state_dict(torch.load('./WeCLIP_model_iter_30000.pth'),strict=False)
    # print('loaded state dict')
    WeCLIP_model.cuda()
    WeCLIP_model.eval()

    proto_save_dir = './proto'
    cluster_result_dir = osp.join(proto_save_dir, 'cluster_result')

    cluster_centers = torch.load(osp.join(cluster_result_dir,'class_ceneters'+'.pt'))
    cluster_centers = {k: v.cuda() for k, v in cluster_centers.items()}
    cluster_context = torch.load(osp.join(cluster_result_dir,'class_context' + '.pt'))
    cluster_context = {k: v.cuda() for k, v in cluster_context.items()}

    seg_score, cam_score,cam_score_lp = validate(model=WeCLIP_model, data_loader=val_loader, cfg=cfg,cluster_centers=cluster_centers,cluster_context=cluster_context)
    logging.info("cams score:")
    logging.info(cam_score)
    logging.info("cams_lp score:")
    logging.info(cam_score_lp)
    logging.info("segs score:")
    logging.info(seg_score)

    return True


if __name__ == "__main__":

    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.dataset.crop_size = args.crop_size

    if args.work_dir is not None:
        cfg.work_dir.dir = args.work_dir

    timestamp = "{0:%Y-%m-%d-%H-%M}".format(datetime.datetime.now())

    base_dir = './WeCLIP_fig'

    cfg.work_dir.ckpt_dir = os.path.join(base_dir)
    cfg.work_dir.pred_dir = os.path.join(base_dir, 'pred_dir')
    cfg.work_dir.tb_logger_dir = os.path.join(base_dir, 'tb_logger_dir')
    cfg.clip_cam_dir = os.path.join(base_dir, 'clip_cam')
    cfg.pt_cam_dir = os.path.join(base_dir, 'pt_cam')
    cfg.entropypt_dir = os.path.join(base_dir, 'entropy_pt')
    cfg.entropyclip_dir = os.path.join(base_dir, 'entropy_clip')
    cfg.clippm_dir = os.path.join(base_dir, 'clip_pm')
    cfg.merge_cam_dir = os.path.join(base_dir, 'merge_cam')
    cfg.pt_pm_dir = os.path.join(base_dir, 'pt_pm')
    cfg.ref_cam_dir = os.path.join(base_dir, 'ref_cam')
    cfg.ref_ptcam_dir = os.path.join(base_dir, 'ref_ptcam')
    os.makedirs(cfg.work_dir.ckpt_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.pred_dir, exist_ok=True)
    os.makedirs(cfg.work_dir.tb_logger_dir, exist_ok=True)
    os.makedirs(cfg.clip_cam_dir, exist_ok=True)
    os.makedirs(cfg.pt_cam_dir, exist_ok=True)
    os.makedirs(cfg.entropypt_dir, exist_ok=True)
    os.makedirs(cfg.entropyclip_dir, exist_ok=True)
    os.makedirs(cfg.clippm_dir, exist_ok=True)
    os.makedirs(cfg.merge_cam_dir, exist_ok=True)
    os.makedirs(cfg.pt_pm_dir, exist_ok=True)
    os.makedirs(cfg.ref_cam_dir, exist_ok=True)
    os.makedirs(cfg.ref_ptcam_dir, exist_ok=True)
    setup_logger(filename=os.path.join(cfg.work_dir.dir, timestamp+'.log'))
    logging.info('\nargs: %s' % args)
    logging.info('\nconfigs: %s' % cfg)

    # setup_seed(1)
    save(cfg=cfg,args=args)
