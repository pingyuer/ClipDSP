import numpy as np
import os
from chainercv.datasets import VOCSemanticSegmentationDataset
from chainercv.evaluations import calc_semantic_segmentation_confusion
from tqdm import tqdm
import torch
def main(args,cfg):
    dataset = VOCSemanticSegmentationDataset(split='val', data_dir=cfg.dataset.root_dir)

    labels = [dataset.get_example_by_keys(i, (1,))[0] for i in tqdm(range(len(dataset)))]
    print('dataset done')
    preds = []
    for id in tqdm(dataset.ids):
        cam_dict = np.load(os.path.join(args.pt_mask_out_dir, id + '.npy'), allow_pickle=True).item()
        cams = cam_dict['high_res']
        bg_score = torch.pow(1 - torch.max(cams, dim=0, keepdims=True)[0], 2.6)
        cams = torch.cat([bg_score, cams], dim=0)
        # cams = np.pad(cams, ((1, 0), (0, 0), (0, 0)), mode='constant', constant_values=args.cam_eval_thres)
        keys = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
        cls_labels = np.argmax(cams, axis=0)
        cls_labels = keys[cls_labels]
        preds.append(cls_labels.copy())

    confusion = calc_semantic_segmentation_confusion(preds, labels)

    gtj = confusion.sum(axis=1)
    resj = confusion.sum(axis=0)
    gtjresj = np.diag(confusion)
    denominator = gtj + resj - gtjresj
    iou = gtjresj / denominator
    under_acti = (resj - gtjresj) / resj
    over_acti = (gtj-gtjresj) / gtj

    for i, val in enumerate(iou):
        print(f"{i}:{val}")
    print({'iou': iou, 'miou': np.nanmean(iou), 'under_acti:': np.nanmean(under_acti) , 'over_acti:': np.nanmean(over_acti)})
