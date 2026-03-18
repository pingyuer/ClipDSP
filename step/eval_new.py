import numpy as np
import os
from chainercv.datasets import VOCSemanticSegmentationDataset
from tqdm import tqdm
from joblib import Parallel, delayed
import torch
def fast_confusion_matrix(pred, label, n_class):
    mask = (label >= 0) & (label < n_class)
    return np.bincount(
        n_class * label[mask].astype(int) + pred[mask],
        minlength=n_class ** 2
    ).reshape(n_class, n_class)

def process_one(idx, dataset, pt_mask_out_dir, args, n_class):
    id = dataset.ids[idx]
    label = dataset.get_example_by_keys(idx, (1,))[0]

    cam_dict = np.load(os.path.join(pt_mask_out_dir, id + '.npy'), allow_pickle=True).item()
    cams = cam_dict['high_res']
    # bg_score = torch.pow(1 - torch.max(cams, dim=0, keepdims=True)[0], 1).cuda()
    # cams = torch.cat([bg_score, cams], dim=0).cuda()
    cams = np.pad(cams, ((1, 0), (0, 0), (0, 0)), mode='constant', constant_values=args.cam_eval_thres)
    keys = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
    cls_labels = np.argmax(cams, axis=0)
    pred = keys[cls_labels]

    confusion = fast_confusion_matrix(pred, label, n_class)
    return confusion

def main(args, cfg):
    dataset = VOCSemanticSegmentationDataset(split='val', data_dir=cfg.dataset.root_dir)
    global pt_mask_out_dir 
    pt_mask_out_dir = args.pt_mask_out_dir
    n_class = 21  # VOC 有 21 类（含背景）

    print('Start parallel prediction + confusion matrix computation...')
    results = Parallel(n_jobs=8)(
        delayed(process_one)(i, dataset, pt_mask_out_dir, args, n_class) for i in tqdm(range(len(dataset)))
    )

    confusion = np.sum(results, axis=0)

    gtj = confusion.sum(axis=1)
    resj = confusion.sum(axis=0)
    gtjresj = np.diag(confusion)
    denominator = gtj + resj - gtjresj
    iou = gtjresj / np.maximum(denominator, 1)
    under_acti = (resj - gtjresj) / np.maximum(resj, 1)
    over_acti = (gtj - gtjresj) / np.maximum(gtj, 1)
    # iu  = dict(zip(range(n_class), iu))

    for i, val in enumerate(iou):
        print(f"{i}:{val}",end = ' ')
    print({
        # 'iou': iou,
        'miou': np.nanmean(iou),
        'under_acti:': np.nanmean(under_acti),
        'over_acti:': np.nanmean(over_acti)
    })