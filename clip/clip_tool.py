import os
import torch
from lxml import etree
from clip.utils import parse_xml_to_dict, scoremap2bbox
from clip.clip_text import class_names, new_class_names, class_names_coco, new_class_names_coco
from tqdm import tqdm
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor, Normalize
import torch.nn.functional as F
import time
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

from pytorch_grad_cam.utils.image import scale_cam_image
import cv2
import numpy as np
import time

class ClipOutputTarget:
    def __init__(self, category):
        self.category = category
    def __call__(self, model_output):
        if len(model_output.shape) == 1:
            return model_output[self.category]
        return model_output[:, self.category]


def get_strided_size(orig_size, stride):
    return ((orig_size[0]-1)//stride+1, (orig_size[1]-1)//stride+1)

def get_strided_up_size(orig_size, stride):
    strided_size = get_strided_size(orig_size, stride)
    return strided_size[0]*stride, strided_size[1]*stride

def generate_clip_fts(image, model, require_all_fts=True):
    model = model.cuda()

    if len(image.shape) == 3:
        image = image.unsqueeze(0)
    h, w = image.shape[-2], image.shape[-1]
    image = image.cuda()
    
    image_features_all, attn_weight_list = model.encode_image(image, h, w, require_all_fts=require_all_fts)
        
    return image_features_all, attn_weight_list


def generate_trans_mat(aff_mask, attn_weight, grayscale_cam):
    aff_mask = aff_mask.view(1,grayscale_cam.shape[0] * grayscale_cam.shape[1])
    aff_mat = attn_weight

    trans_mat = aff_mat / torch.sum(aff_mat, dim=0, keepdim=True)
    trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)

    for _ in range(2):
        trans_mat = trans_mat / torch.sum(trans_mat, dim=0, keepdim=True)
        trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)
    trans_mat = (trans_mat + trans_mat.transpose(1, 0)) / 2

    for _ in range(1):
        trans_mat = torch.matmul(trans_mat, trans_mat)

    trans_mat = trans_mat * aff_mask
    
    return trans_mat


def compute_trans_mat(attn_weight):
    aff_mat = attn_weight

    trans_mat = aff_mat / torch.sum(aff_mat, dim=0, keepdim=True)
    trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)

    for _ in range(2):
        trans_mat = trans_mat / torch.sum(trans_mat, dim=0, keepdim=True)
        trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)
    trans_mat = (trans_mat + trans_mat.transpose(1, 0)) / 2

    for _ in range(1):
        trans_mat = torch.matmul(trans_mat, trans_mat)

    trans_mat = trans_mat

    return trans_mat


def generate_trans_mat_seg(aff_mask, attn_weight, grayscale_cam):
    aff_mask = aff_mask.view(1,grayscale_cam.shape[0] * grayscale_cam.shape[1])
    aff_mat = attn_weight

    trans_mat = aff_mat / torch.sum(aff_mat, dim=0, keepdim=True)
    trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)

    for _ in range(2):
        trans_mat = trans_mat / torch.sum(trans_mat, dim=0, keepdim=True)
        trans_mat = trans_mat / torch.sum(trans_mat, dim=1, keepdim=True)
    trans_mat = (trans_mat + trans_mat.transpose(1, 0)) / 2

    for _ in range(1):
        trans_mat = torch.matmul(trans_mat, trans_mat)

    trans_mat = trans_mat * aff_mask
    
    return trans_mat

def get_lpcam_voc(image,label_index,features,cluster_centers,cluster_context):
    cluster_feature = cluster_centers[label_index]
    context_feature = cluster_context[label_index]
    cams = []
    for feature in features:
        h, w = feature.shape[1], feature.shape[2]
        att_maps = []
        for j in range(cluster_feature.shape[0]):
            cluster_feature_here = cluster_feature[j].repeat(h, w, 1)
            feature_here = feature.permute((1, 2, 0)).reshape(h, w, 2048)
            attention_map = F.cosine_similarity(feature_here, cluster_feature_here, 2).unsqueeze(0).unsqueeze(0)
            att_maps.append(attention_map)
        sort_result = torch.sort(torch.cat(att_maps, 0), dim=0,descending=True)[0]
        kk = 20
        sort_top_k = sort_result[:kk]
        sort_top_10 = sort_result[:10]
        sort_top_15 = sort_result[:15]
        sort_top_5 = sort_result[:5]
        att_map = torch.mean(sort_top_k, 0, keepdim=True)
        att_map_15 = torch.mean(sort_top_15,0, keepdim=True)
        att_map_10 = torch.mean(sort_top_10,0, keepdim=True)
        # att_map_5 = torch.mean(sort_top_5,0,keepdim=True)
        if context_feature.shape[0] > 0:
            context_attmaps = []
            for j in range(context_feature.shape[0]):
                context_feature_here = context_feature[j]
                context_feature_here = context_feature_here.repeat(h, w, 1)
                context_attmap = F.cosine_similarity(feature_here, context_feature_here, 2).unsqueeze(
                    0).unsqueeze(0)
                context_attmaps.append(context_attmap.unsqueeze(0))
            # context_attmap = torch.max(torch.cat(context_attmaps, 0), 0)[0]
            SS=20
            sort_result_context = torch.sort(torch.cat(context_attmaps, 0),dim=0,descending=True)[0]
            context_sort_top_k = sort_result_context[:SS]

            context_sort_top_15 = sort_result_context[:15]
            context_sort_top_10 = sort_result_context[:10]
            # context_sort_top_5 = sort_result_context[:5]
            context_attmap = torch.mean(context_sort_top_k,0)
            context_attmap_15 = torch.mean(context_sort_top_15,0)
            context_attmap_10 = torch.mean(context_sort_top_10,0)
            # context_attmap_5 = torch.mean(context_sort_top_5, 0)

            att_map_10_10 = F.relu(att_map_10-context_attmap_10)
            att_map_15_15 = F.relu(att_map_15-context_attmap_15)
            # att_map_5_5 = F.relu(att_map_5-context_attmap_5)
            att_map_20_20 = F.relu(att_map-context_attmap)
            att_map = (att_map_10_10+att_map_15_15+att_map_20_20)/3
        cam = F.interpolate(att_map,(image.shape[-2]//16,image.shape[-1]//16),mode='bilinear',align_corners=False)
        cams.append(cam)
    cam = torch.mean(torch.cat(cams,0),0)
    #1 20 20
        # attention_map1 = F.interpolate(att_map, strided_size, mode='bilinear', align_corners=False)[:, 0, :,
        #                     :]
        # attention_map2 = F.interpolate(att_map, strided_up_size, mode='bilinear', align_corners=False)[:, 0,
        #                     :size[0], :size[1]]
        # strided_cam.append(attention_map1)
        # highres_cam.append(attention_map2)
    return cam

def perform_single_voc_lpcam(img_path, image,cls_label, image_features, attn_weight_list, seg_attn, bg_text_features,
                       fg_text_features, cam,resnet,cluster_centers,cluster_context,scales = [0.5,1,1.5,2],mode='train', require_seg_trans=False,name=None,cfg=None):
    bg_text_features = bg_text_features
    fg_text_features = fg_text_features

    ori_image = Image.open(img_path)
    ori_height, ori_width = np.asarray(ori_image).shape[:2]
    label_id_list = np.unique(ori_image)
    label_id_list = (label_id_list - 1).tolist()
    if 255 in label_id_list:
        label_id_list.remove(255)
    if 254 in label_id_list:
        label_id_list.remove(254)


    label_list = []
    for lid in label_id_list:
        label_list.append(new_class_names[int(lid)])
    label_id_list = [int(lid) for lid in label_id_list]

    image = image.unsqueeze(0)
    h, w = image.shape[-2], image.shape[-1]

    highres_cam_to_save = []
    keys = []

    cam_refined_list = []
    cam_refined_list_lp = []
    cam_woref=[]
    ptcam_woref=[]
    bg_features_temp = bg_text_features  # [bg_id_for_each_image[im_idx]].to(device_id)
    fg_features_temp = fg_text_features[label_id_list]
    text_features_temp = torch.cat([fg_features_temp, bg_features_temp], dim=0)
    input_tensor = [image_features, text_features_temp, h, w]
    # ms_input = 
    flip_img = image.flip(-1)
    features = []
    combined_input = torch.cat([image, flip_img], dim=0)
    for sca in scales:
        scaled_input = F.interpolate(combined_input, scale_factor=sca, mode='bilinear', align_corners=False)
        # print(scaled_input.shape)
        feature = resnet(scaled_input,cls_label)
        features.append((feature[0] + feature[1].flip(-1)))
    
    for idx, label in enumerate(label_list):
        label_index = new_class_names.index(label)
        keys.append(label_index)
        targets = [ClipOutputTarget(label_list.index(label))]
        # time1 = time.time()
        # time1 =time.time()
        grayscale_cam, logits_per_image, attn_weight_last = cam(input_tensor=input_tensor,
                                                                targets=targets,
                                                                target_size=None)  # (ori_width, ori_height))
        # print('grad',time.time()-time1)
        # print(h,w,grayscale_cam.shape)
        # time2 = time.time()
        
        lpcam = get_lpcam_voc(image,label_index,features,cluster_centers,cluster_context)
        grayscale_cam1 = lpcam.detach()
        # print('lpcam',time.time()-time2)
        # grayscale_cam = np.array(lpcam.cpu())
        grayscale_cam1 = grayscale_cam1[0, :]
        grayscale_cam = grayscale_cam[0, :]

        # grayscale_cam_highres = cv2.resize(grayscale_cam, (w, h))
        # highres_cam_to_save.append(torch.tensor(grayscale_cam_highres))

        if idx == 0:
            if require_seg_trans == True:
                attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
                attn_weight = attn_weight[:, 1:, 1:][-6:] #-8

                # attn_diff = torch.abs(seg_attn - attn_weight)
                attn_diff = seg_attn - attn_weight
                attn_diff = torch.sum(attn_diff.flatten(1), dim=1)
                diff_th = torch.mean(attn_diff)

                attn_mask = torch.zeros_like(attn_diff)
                attn_mask[attn_diff <= diff_th] = 1

                attn_mask = attn_mask.reshape(-1, 1, 1)
                attn_mask = attn_mask.expand_as(attn_weight)
                attn_weight = torch.sum(attn_mask*attn_weight, dim=0) / (torch.sum(attn_mask, dim=0)+1e-5)

                attn_weight = attn_weight.detach()
                attn_weight = attn_weight * seg_attn.squeeze(0).detach()
            else:
                attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
                attn_weight = attn_weight[:, 1:, 1:][-8:]
                attn_weight = torch.mean(attn_weight, dim=0)  # (1, hw, hw)
                attn_weight = attn_weight.detach()
            _trans_mat = compute_trans_mat(attn_weight)
        _trans_mat = _trans_mat.float()
        np_grayscale_cam = grayscale_cam
        box, cnt = scoremap2bbox(scoremap=np_grayscale_cam, threshold=0.4, multi_contour_eval=True)
        aff_mask = torch.zeros((grayscale_cam.shape[0], grayscale_cam.shape[1])).cuda()
        for i_ in range(cnt):
            x0_, y0_, x1_, y1_ = box[i_]
            aff_mask[y0_:y1_, x0_:x1_] = 1
        
        aff_mask = aff_mask.view(1, grayscale_cam.shape[0] * grayscale_cam.shape[1])
        # print(_trans_mat.shape, aff_mask.shape, grayscale_cam.shape)
        trans_mat = _trans_mat*aff_mask

        cam_to_refine = torch.from_numpy(grayscale_cam).cuda()
        cam_to_refine_lp = grayscale_cam1
        cam_woref.append(cam_to_refine)
        ptcam_woref.append(cam_to_refine_lp)
        cam_to_refine = cam_to_refine.view(-1, 1)
        cam_to_refine_lp = cam_to_refine_lp.view(-1,1)
        cam_refined = torch.matmul(trans_mat, cam_to_refine).reshape(h // 16, w // 16)
        cam_refined_lp = torch.matmul(trans_mat, cam_to_refine_lp).reshape(h // 16, w // 16)
        cam_refined_list.append(cam_refined)
        cam_refined_list_lp.append(cam_refined_lp)
    if(name is not None) and (cfg is not None):
        cam_woref=torch.stack(cam_woref,dim=0)
        ptcam_woref = torch.stack(ptcam_woref,dim=0)
        torch.save(cam_woref.cpu(),os.path.join(cfg.clip_cam_dir,name+'.pt'))
        torch.save(ptcam_woref.cpu(),os.path.join(cfg.pt_cam_dir,name+'.pt'))
    if mode == 'train':
        return cam_refined_list,cam_refined_list_lp, keys, w, h
    else:
        return cam_refined_list,cam_refined_list_lp, keys, ori_width, ori_height


def perform_single_voc_cam(img_path, image, image_features, attn_weight_list, seg_attn, bg_text_features,
                       fg_text_features, cam, mode='train', require_seg_trans=False,ifnew = None,pseudo_cls = None):
    bg_text_features = bg_text_features
    fg_text_features = fg_text_features

    ori_image = Image.open(img_path)
    ori_height, ori_width = np.asarray(ori_image).shape[:2]
    if ifnew ==None:
        label_id_list = np.unique(ori_image)
        label_id_list = (label_id_list - 1).tolist()
        if 255 in label_id_list:
            label_id_list.remove(255)
        if 254 in label_id_list:
            label_id_list.remove(254)
    if ifnew == 'new':
        pseudo_cls = pseudo_cls.squeeze(0)
        label_id = torch.nonzero(pseudo_cls).squeeze(1).cpu()
        label_id_list = label_id.numpy()
        label_id_list = label_id_list.tolist()




    label_list = []
    for lid in label_id_list:
        label_list.append(new_class_names[int(lid)])
    label_id_list = [int(lid) for lid in label_id_list]

    image = image.unsqueeze(0)
    h, w = image.shape[-2], image.shape[-1]

    highres_cam_to_save = []
    keys = []

    cam_refined_list = []

    bg_features_temp = bg_text_features # [bg_id_for_each_image[im_idx]].to(device_id)

    fg_features_temp = fg_text_features[label_id_list]
    # fg_features_temp_mean = torch.mean(fg_features_temp,dim=0).unsqueeze(0)
    # bg_features_temp = (bg_features_temp - 0.5*fg_features_temp_mean)*2

    text_features_temp = torch.cat([fg_features_temp, bg_features_temp], dim=0)
    input_tensor = [image_features, text_features_temp.cuda(), h, w]

    for idx, label in enumerate(label_list):
        label_index = new_class_names.index(label)
        keys.append(label_index)
        targets = [ClipOutputTarget(label_list.index(label))]
        # time1 = time.time()
        grayscale_cam, logits_per_image, attn_weight_last = cam(input_tensor=input_tensor,
                                                                targets=targets,
                                                                target_size=None)  # (ori_width, ori_height))
        # print(time.time()-time1)
        grayscale_cam = grayscale_cam[0, :]

        # grayscale_cam_highres = cv2.resize(grayscale_cam, (w, h))
        # highres_cam_to_save.append(torch.tensor(grayscale_cam_highres))

        if idx == 0:
            if require_seg_trans == True:
                attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
                attn_weight = attn_weight[:, 1:, 1:][-6:] #-8

                # attn_diff = torch.abs(seg_attn - attn_weight)
                attn_diff = seg_attn - attn_weight
                attn_diff = torch.sum(attn_diff.flatten(1), dim=1)
                diff_th = torch.mean(attn_diff)

                attn_mask = torch.zeros_like(attn_diff)
                attn_mask[attn_diff <= diff_th] = 1

                attn_mask = attn_mask.reshape(-1, 1, 1)
                attn_mask = attn_mask.expand_as(attn_weight)
                attn_weight = torch.sum(attn_mask*attn_weight, dim=0) / (torch.sum(attn_mask, dim=0)+1e-5)

                attn_weight = attn_weight.detach()
                attn_weight = attn_weight * seg_attn.squeeze(0).detach()
            else:
                attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
                attn_weight = attn_weight[:, 1:, 1:][-8:]
                attn_weight = torch.mean(attn_weight, dim=0)  # (1, hw, hw)
                attn_weight = attn_weight.detach()
            _trans_mat = compute_trans_mat(attn_weight)
        _trans_mat = _trans_mat.float()

        box, cnt = scoremap2bbox(scoremap=grayscale_cam, threshold=0.4, multi_contour_eval=True)
        aff_mask = torch.zeros((grayscale_cam.shape[0], grayscale_cam.shape[1])).cuda()
        for i_ in range(cnt):
            x0_, y0_, x1_, y1_ = box[i_]
            aff_mask[y0_:y1_, x0_:x1_] = 1

        aff_mask = aff_mask.view(1, grayscale_cam.shape[0] * grayscale_cam.shape[1])
        trans_mat = _trans_mat*aff_mask

        cam_to_refine = torch.FloatTensor(grayscale_cam).cuda()
        cam_to_refine = cam_to_refine.view(-1, 1)
        # cam_refined = cam_to_refine.reshape(h // 16, w // 16)
        cam_refined = torch.matmul(trans_mat, cam_to_refine).reshape(h // 16, w // 16)
        cam_refined_list.append(cam_refined)

    if mode == 'train':
        return cam_refined_list, keys, w, h
    else:
        return cam_refined_list, keys, ori_width, ori_height




def generate_cam_label(cam_refined_list, keys, w, h):
    refined_cam_to_save = []
    refined_cam_all_scales = []
    for cam_refined in cam_refined_list:
        cam_refined = cam_refined.cpu().numpy().astype(np.float32)
        cam_refined_highres = scale_cam_image([cam_refined], (w, h))[0]
        refined_cam_to_save.append(torch.tensor(cam_refined_highres))

    keys = torch.tensor(keys)

    refined_cam_all_scales.append(torch.stack(refined_cam_to_save,dim=0))

    refined_cam_all_scales = refined_cam_all_scales[0]
    
    return {'keys': keys.numpy(), 'refined_cam':refined_cam_all_scales}




def perform_single_coco_cam(img_path, image, image_features, attn_weight_list, seg_attn, bg_text_features,
                        fg_text_features, cam, mode='train', require_all_fts=True, require_seg_trans=False):
    bg_text_features = bg_text_features.cuda()
    fg_text_features = fg_text_features.cuda()

    ori_image = Image.open(img_path)
    ori_height, ori_width = np.asarray(ori_image).shape[:2]
    label_id_list = np.unique(ori_image)
    label_id_list = (label_id_list-1).tolist()
    if 255 in label_id_list:
        label_id_list.remove(255)
    if 254 in label_id_list:
        label_id_list.remove(254)

    # print(label_id_list)
    label_list = []
    for lid in label_id_list:
        label_list.append(new_class_names_coco[int(lid)])
    label_id_list = [int(lid) for lid in label_id_list]

    image = image.unsqueeze(0)
    h, w = image.shape[-2], image.shape[-1]

    highres_cam_to_save = []
    keys = []

    cam_refined_list = []

    bg_features_temp = bg_text_features.cuda()  # [bg_id_for_each_image[im_idx]].to(device_id)
    fg_features_temp = fg_text_features[label_id_list].cuda()
    text_features_temp = torch.cat([fg_features_temp, bg_features_temp], dim=0)
    input_tensor = [image_features, text_features_temp.cuda(), h, w]

    for idx, label in enumerate(label_list):
        label_index = new_class_names_coco.index(label)
        keys.append(label_index)
        targets = [ClipOutputTarget(label_list.index(label))]
        grayscale_cam, logits_per_image, attn_weight_last = cam(input_tensor=input_tensor,
                                                                targets=targets,
                                                                target_size=None)  # (ori_width, ori_height))

        grayscale_cam = grayscale_cam[0, :]

        grayscale_cam_highres = cv2.resize(grayscale_cam, (w, h))
        highres_cam_to_save.append(torch.tensor(grayscale_cam_highres))

        # if idx == 0:
        #     attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
        #     attn_weight = attn_weight[:, 1:, 1:][-8:]
        #     attn_weight = torch.mean(attn_weight, dim=0)  # (1, hw, hw)
        #     attn_weight = attn_weight.detach()
        #     if require_seg_trans == True:
        #         attn_weight = attn_weight * seg_attn.squeeze(0).detach()
        if idx == 0:
            if require_seg_trans == True:
                attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
                attn_weight = attn_weight[:, 1:, 1:][-10:]  # -8

                # attn_diff = torch.abs(seg_attn - attn_weight)
                attn_diff = seg_attn - attn_weight
                attn_diff = torch.sum(attn_diff.flatten(1), dim=1)
                diff_th = torch.mean(attn_diff)

                attn_mask = torch.zeros_like(attn_diff)
                attn_mask[attn_diff <= diff_th] = 1

                attn_mask = attn_mask.reshape(-1, 1, 1)
                attn_mask = attn_mask.expand_as(attn_weight)
                attn_weight = torch.sum(attn_mask * attn_weight, dim=0) / (torch.sum(attn_mask, dim=0) + 1e-5)

                attn_weight = attn_weight.detach()
                attn_weight = attn_weight * seg_attn.squeeze(0).detach()
            else:
                attn_weight = torch.cat([attn_weight_list, attn_weight_last], dim=0)
                attn_weight = attn_weight[:, 1:, 1:][-8:]
                attn_weight = torch.mean(attn_weight, dim=0)  # (1, hw, hw)
                attn_weight = attn_weight.detach()
            _trans_mat = compute_trans_mat(attn_weight)
        _trans_mat = _trans_mat.float()

        box, cnt = scoremap2bbox(scoremap=grayscale_cam, threshold=0.7, multi_contour_eval=True)
        aff_mask = torch.zeros((grayscale_cam.shape[0], grayscale_cam.shape[1]))
        for i_ in range(cnt):
            x0_, y0_, x1_, y1_ = box[i_]
            aff_mask[y0_:y1_, x0_:x1_] = 1

        aff_mask = aff_mask.view(1, grayscale_cam.shape[0] * grayscale_cam.shape[1])
        trans_mat = _trans_mat.cuda() * aff_mask.cuda()

        cam_to_refine = torch.FloatTensor(grayscale_cam).cuda()
        cam_to_refine = cam_to_refine.view(-1, 1)

        cam_refined = torch.matmul(trans_mat, cam_to_refine).reshape(h // 16, w // 16)
        cam_refined_list.append(cam_refined)

    if mode == 'train':
        return cam_refined_list, keys, w, h
    else:
        return cam_refined_list, keys, ori_width, ori_height


