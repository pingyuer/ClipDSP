import argparse
import os
import sys
import logging
from collections import OrderedDict

import imageio.v2 as imageio
import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from utils.PAR import PAR
from datasets import voc
from model.model_excel import ExCEL_model
from model.model_excel_pseudo import ExCEL_model_pseudo
from tqdm import tqdm
from utils.affutils import refine_cams_with_aff_pt, refine_cams_with_bkg_weclip,refine_cams_with_aff_seco
from model.losses import get_seg_loss, get_aff_loss
from utils.camutils import cams_to_affinity_label, get_mask_by_radius, lam_to_label, cure_attr_map
from utils import imutils
from utils import evaluate, imutils
from utils.dcrf import DenseCRF
from utils.pyutils import format_tabs_multi_metircs, setup_logger, convert_test_seg2RGB

parser = argparse.ArgumentParser()
parser.add_argument("--model_path", default="/home/labcv/dyj_WSSS/exp6.7/ExCEL-main/view_w/voc/2025-11/voc_train_voc_12-06-47-19/checkpoints/model_iter_30000.pth", type=str, help="model_path")
parser.add_argument("--model", default="ExCEL_ViT-B/16", type=str, help="custom clip")
parser.add_argument("--dataset_name", default="pascal_voc", type=str, help="custom clip")
parser.add_argument("--attr_json", default="./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json", type=str, help="custom clip")
parser.add_argument("--num_attri", default=112, type=int, help="number of attribution tokens")
parser.add_argument("--embedding_dim", default=256, type=int, help="number of attribution tokens")
parser.add_argument("--in_channels", default=768, type=int, help="number of attribution tokens")
parser.add_argument("--crf_post", default=True, type=lambda x: x.lower() in ["true", "1", "yes"], help="take cam as seg")
parser.add_argument("--resize_size", default=320, type=int, help="resize the long side")
parser.add_argument("--scales", default=[0.7, 1.0,1.2,1.5], help="multi_scales for seg")
parser.add_argument("--infer_set", default="train", type=str, help="infer_set")
parser.add_argument("--data_folder", default='../VOC2012/', type=str, help="dataset folder")
parser.add_argument("--test_data_folder", default='../VOC2012/', type=str, help="dataset folder")
parser.add_argument("--pooling", default="gmp", type=str, help="pooling method")
parser.add_argument("--list_folder", default='datasets/voc', type=str, help="train/val/test list file")
parser.add_argument("--pretrained", default=True, type=bool, help="use imagenet pretrained weights")
parser.add_argument("--num_classes", default=21, type=int, help="number of classes")
parser.add_argument("--ignore_index", default=255, type=int, help="random index")

par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
def _validate(model=None, data_loader=None, args=None):
    model.eval()
    with torch.no_grad(), torch.cuda.device(0):
        model.cuda()
        gts, seg_pred ,aff_seg_pred= [], [],[]
        count = 0 
        for idx, data in tqdm(enumerate(data_loader), total=len(data_loader), ncols=100, ascii=" >="):
            # count += 1
            # if count >= 50:
            #     break
            name, inputs, labels, cls_label = data
            inputs = inputs.cuda()
            inputs_320  = F.interpolate(inputs, size=[320, 320], mode='bilinear', align_corners=False)
            labels = labels.cuda()
            cls_label = cls_label.cuda()
            _, _, h, w = inputs.shape

            seg_list = []
            # first scale
            _h, _w = args.resize_size, args.resize_size
            _inputs = F.interpolate(inputs, size=[_h, _w], mode='bilinear', align_corners=False)
            inputs_cat = torch.cat([_inputs, _inputs.flip(-1)], dim=0)
            # inputs_cat = torch.cat([inputs_320, inputs_320.flip(-1)], dim=0)
            # inputs_denorm = imutils.denormalize_img2(inputs_cat.clone())
            # print(inputs_cat.shape)
            segs, fts_diver, attr_maps_raw, attn_weights, attn_pred = model(inputs_cat,cls_label)

            segs_clone = torch.softmax(segs,dim=1).clone()
            segs_min = segs_clone.amin(dim=(2,3),keepdim=True)
            segs_max = segs_clone.amax(dim=(2,3),keepdim=True)
            segs_clone = (segs_clone-segs_min)/(segs_max-segs_min+1e-5)
            segs_clone_copy = segs_clone.clone()
            segs_clone_copy = F.interpolate(segs_clone_copy, size=[h, w], mode='bilinear', align_corners=False)
            segs_clone = segs_clone[:, 1:, :, :]#relu?

            aff_seg_list = []
            for i, attr_map in enumerate(attr_maps_raw):
                cls_label_i = cls_label[0]
                attn_weight = attn_weights[:, i, ...]
                seg_attn = attn_pred[i, ...].unsqueeze(0) 
                cls_lst = torch.where(cls_label_i)[0].to('cpu')
                # refined_attr_maps, refined_pt_maps,cls_lst = refine_cams_with_aff_seco(attr_map,segs_clone[i], attn_weight, cls_label_i,size=[320,320], seg_attn=seg_attn, caa_thre=0.79)
                seg_cam_lst= []
                # segs_cpu = segs.to('cpu')
                for j in cls_lst:
                    seg_cam_lst.append(segs_clone[i][j])
                    pt_cam_labels,_ = refine_cams_with_bkg_weclip(seg_cam_lst,inputs_cat[i], cls_lst, par, size=inputs.shape[2:] ,wo_argmax=True)
                aff_seg = segs_clone_copy[i].unsqueeze(0)
                # aff_seg = segs_clone_copy
                # aff_seg = torch.zeros(1, 21, h, w, dtype=pt_cam_labels.dtype, device=pt_cam_labels.device)
                # aff_seg[:, 0] = pt_cam_labels[:, 0]
                for i, cls in enumerate(cls_lst):
                    aff_seg[:, cls+1] = pt_cam_labels[:, i+1]
                # aff_pseudos.append(attr_aff_labels)
                # pt_pseudos.append(pt_cam_labels)
            # print(segs.shape)
                
                aff_seg_list.append(aff_seg)
            aff_seg = torch.cat(aff_seg_list,dim = 0 )
            aff_seg = (aff_seg[:1] + aff_seg[1:].flip(-1)) / 2
            segs = F.interpolate(segs, size=(h, w), mode='bilinear', align_corners=False)
            segs = (segs[:1] + segs[1:].flip(-1)) / 2
            # seg_list.append(segs[0].unsqueeze(0))
            seg_list.append(segs)

            # other scales
            for sc in args.scales:
                # print(args.scales)
                if sc != 1.0:
                    _h, _w = int(args.resize_size * sc), int(args.resize_size * sc)

                    _inputs = F.interpolate(inputs, size=[_h, _w], mode='bilinear', align_corners=False)
                    inputs_cat = torch.cat([_inputs, _inputs.flip(-1)], dim=0)

                    segs = model(inputs_cat,cls_label)[0]
                    # print(h,w)
                    segs = F.interpolate(segs, size=(h, w), mode='bilinear', align_corners=False)
                    seg = (segs[:1] + segs[1:].flip(-1)) / 2
                    seg_list.append(seg)

            # average over scales
            segs = torch.mean(torch.stack(seg_list, dim=0), dim=0)
            resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)
            aff_seg_pred += list(torch.argmax(aff_seg, dim=1).cpu().numpy().astype(np.int16))
            seg_pred += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
            gts += list(labels.cpu().numpy().astype(np.int16))

            if args.crf_post:
                np.save(os.path.join(args.logits_dir, name[0] + '.npy'),
                        {"msc_seg": aff_seg.cpu().numpy()})
            elif args.infer_set == 'test':
                prob = F.softmax(segs, dim=1)[0].cpu().numpy()
                pred = np.argmax(prob, axis=0)
                convert_test_seg2RGB(pred.astype(np.uint8),
                                     os.path.join(args.test_segs_dir, name[0] + ".png"))
    aff_seg_score = evaluate.scores(gts,aff_seg_pred)
    seg_score = evaluate.scores(gts, seg_pred)
    logging.info('raw_seg_score:')
    metrics_tab = format_tabs_multi_metircs(
        [seg_score], ["confusion", "precision", "recall", 'iou'], cat_list=voc.class_list)
    logging.info("\n" + metrics_tab)
    aff_metrics_tab = format_tabs_multi_metircs(
        [aff_seg_score], ["confusion", "precision", "recall", 'iou'], cat_list=voc.class_list)
    logging.info("\n" + aff_metrics_tab)
    return seg_score

def crf_proc(args):
    print("crf post-processing...")

    txt_name = os.path.join(args.list_folder, args.infer_set) + '.txt'
    with open(txt_name) as f:
        name_list = [x for x in f.read().split('\n') if x]

    images_path = os.path.join(args.data_folder, 'JPEGImages')
    labels_path = os.path.join(args.data_folder, 'SegmentationClassAug')

    post_processor = DenseCRF(
        iter_max=10,
        pos_xy_std=1,
        pos_w=3,
        bi_xy_std=67,
        bi_rgb_std=3,
        bi_w=4,
    )

    def _job(i):
        name = name_list[i]
        # load logits
        logit = np.load(os.path.join(args.logits_dir, name + ".npy"),
                        allow_pickle=True).item()['msc_seg']

        # load image
        image = imageio.imread(os.path.join(images_path, name + ".jpg")).astype(np.float32)
        H, W, _ = image.shape

        # load label (may differ in size)
        if "test" in args.infer_set:
            label = image[:, :, 0]
        else:
            label = imageio.imread(os.path.join(labels_path, name + ".png"))

        # ensure label is 2D
        if label.ndim == 3:
            label = label[:, :, 0]

        # resize label to match image H×W
        if label.shape != (H, W):
            label_tensor = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
            label = F.interpolate(label_tensor, size=(H, W), mode='nearest').squeeze().long().numpy()

        # apply CRF
        prob = F.softmax(torch.from_numpy(logit), dim=1)[0].numpy()
        image_uint8 = image.astype(np.uint8)
        prob = post_processor(image_uint8, prob)
        pred = np.argmax(prob, axis=0)

        # save results
        os.makedirs(args.segs_dir, exist_ok=True)
        os.makedirs(args.segs_rgb_dir, exist_ok=True)
        imageio.imsave(os.path.join(args.segs_dir, name + ".png"), pred.astype(np.uint8))
        imageio.imsave(os.path.join(args.segs_rgb_dir, name + ".png"),
                       imutils.encode_cmap(pred).astype(np.uint8))

        if args.infer_set == 'test':
            convert_test_seg2RGB(pred.astype(np.uint8),
                                 os.path.join(args.test_segs_dir, name + ".png"))

        return pred, label

    n_jobs = max(1, int(os.cpu_count() * 0.8))
    results = joblib.Parallel(n_jobs=n_jobs, verbose=10, pre_dispatch="all")(
        [joblib.delayed(_job)(i) for i in range(len(name_list))])

    preds, gts = zip(*results)
    crf_score = evaluate.scores(gts, preds)
    logging.info('crf_seg_score:')
    metrics_tab_crf = format_tabs_multi_metircs(
        [crf_score], ["confusion", "precision", "recall", 'iou'], cat_list=voc.class_list)
    logging.info("\n" + metrics_tab_crf)
    return crf_score

def validate(args):
    val_dataset = voc.VOC12SegDataset(
        root_dir=args.data_folder,
        name_list_dir=args.list_folder,
        split=args.infer_set,
        stage=args.infer_set,
        aug=False,
        ignore_index=args.ignore_index,
        num_classes=args.num_classes,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=False)

    model = ExCEL_model_pseudo(
        clip_model=args.model,
        embedding_dim=args.embedding_dim,
        in_channels=args.in_channels,
        dataset_name=args.dataset_name,
        num_classes=args.num_classes,
        num_atrr_clusters=args.num_attri,
        json_file=args.attr_json,
        img_size=args.resize_size,
        mode=args.infer_set,
        device='cuda'
    )
    model.cuda()
    trained_state_dict = torch.load(args.model_path, map_location='cpu')
    new_state_dict = OrderedDict()
    for k, v in trained_state_dict.items():
        k = k.replace('module.', '')
        if 'encoder.visual.positional_embedding' not in k:
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict, strict=False)
    model.eval()
    seg_score = _validate(model=model, data_loader=val_loader, args=args)
    torch.cuda.empty_cache()
    # run plain validation if not doing CRF
    if not args.crf_post:
        _validate(model=model, data_loader=val_loader, args=args)
    else:
        crf_proc(args)

    return True

if __name__ == "__main__":
    args = parser.parse_args()

    base_dir = args.model_path.split("checkpoints/")[0] + f'/{args.infer_set}/'
    cpt_name = args.model_path.split("checkpoints/")[-1].replace('.pth', '')
    args.logits_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/logits")
    args.segs_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/seg_preds")
    args.segs_rgb_dir = os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/seg_preds_rgb")

    os.makedirs(args.logits_dir, exist_ok=True)
    os.makedirs(args.segs_dir, exist_ok=True)
    os.makedirs(args.segs_rgb_dir, exist_ok=True)

    if args.infer_set == 'test':
        crf = 'crf' if args.crf_post else 'no_crf'
        args.test_segs_dir = os.path.join(
            base_dir, f"{args.infer_set}_{cpt_name}_segs_{crf}/results/VOC2012/Segmentation/comp6_test_cls/")
        os.makedirs(args.test_segs_dir, exist_ok=True)
        args.data_folder = args.test_data_folder

    setup_logger(filename=os.path.join(base_dir, f"{args.infer_set}_{cpt_name}_segs/results.log"))
    print(args)
    validate(args)