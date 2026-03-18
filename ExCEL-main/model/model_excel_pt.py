
import torch
import torch.nn as nn
import torch.nn.functional as F
from .segformer_head import SegFormerHead
import numpy as np
import os
from torchvision.transforms import Compose, Normalize
from .decoder.TransDecoder import DecoderTransformer
import clip
from datasets.clip_text import new_class_names, BACKGROUND_CATEGORY,new_class_names_coco, BACKGROUND_CATEGORY_COCO,new_class_names2
from .load_attr import attr_aggregate
from model.resnet.resnet50_seg import Net_feature

class ExCEL_model_pt(nn.Module):
    def __init__(self,  clip_model=None, embedding_dim=256, in_channels=512, dataset_name='pascal_voc', \
                        num_classes=21, num_atrr_clusters=112, json_file='./gpt4.0_cluster_a_photo_of4.json',\
                        img_size=320, mode='train', device='cuda'):

        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.encoder, _ = clip.load(clip_model, device=device)
        self.encoder.visual.reload_self_attn(layers=6, feat_size=img_size//16, mode=mode)
        self.encoder.eval()
        self.in_channels = in_channels

        self.decoder_fts_fuse = SegFormerHead(in_channels=self.in_channels,embedding_dim=self.embedding_dim,
                                              num_classes=self.num_classes, index=12)
        self.decoder = DecoderTransformer(width=self.embedding_dim, layers=3, heads=8, output_dim=self.num_classes)

        text_prompts = new_class_names2+BACKGROUND_CATEGORY if num_classes <= 21 else new_class_names_coco+BACKGROUND_CATEGORY_COCO
        self.integral_text_features = clip.encode_text_with_prompt_ensemble(self.encoder, text_prompts, device, prompt_templates=['a clean origami {}.'])
        self.text_attr, self.attr_flag = attr_aggregate(self.integral_text_features, dataset_name, num_classes-1, num_atrr_clusters, json_file)
        
        self.resnet = Net_feature()
        self.resnet.load_state_dict(torch.load('./res50_seg.pth'))
        print('resnet ckpt loaded!')
    def get_param_groups(self):

        param_groups = [[], [], [], []]  # backbone; backbone_norm; cls_head; seg_head;

        for param in list(self.decoder.parameters()):
            param_groups[3].append(param)
        for param in list(self.decoder_fts_fuse.parameters()):
            param_groups[2].append(param)

        return param_groups

    def forward(self, img, ex_feats=None):

        if ex_feats is not None:
            image_features_, attn_weights_, all_feats_ = clip.generate_clip_fts(img, self.encoder, return_weights=True, ex_feats=ex_feats)
            attr_maps_raw_ = clip.clip_feature_surgery(image_features_, self.text_attr.permute(1,0))[:,1:,:self.num_classes-1]
            return attr_maps_raw_

        b, c, h, w = img.shape
        self.encoder.eval()
        image_features, attn_weights, all_feats = clip.generate_clip_fts(img, self.encoder, return_weights=True)
        attr_maps_raw = clip.clip_feature_surgery(image_features, self.text_attr.permute(1,0))[:,1:,:self.num_classes-1]
        # attr_maps_raw = clip.clip_feature_surgery(image_features, self.integral_text_features)[:,1:,:self.num_classes-1]

        all_img_tokens =  all_feats[:, :, 1:, ...]
        all_img_tokens = all_img_tokens.permute(0, 1, 3, 2)
        all_img_tokens = all_img_tokens.reshape(12, b, all_img_tokens.size(-2), h//16, w //16) #(11, b, c, h, w)

        fts = self.decoder_fts_fuse(all_img_tokens)
        attn_fts = fts.clone()
        _, _, fts_h, fts_w = fts.shape
        
        seg, seg_attn_weight_list = self.decoder(fts)
        
        f_b, f_c, f_h, f_w = attn_fts.shape
        attn_fts_flatten = attn_fts.reshape(f_b, f_c, f_h*f_w)
        attn_fts_flatten = F.normalize(attn_fts_flatten, dim=1)
        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)
        attn_pred = (attn_pred - torch.mean(attn_pred) * 1.) * 3.0
        attn_pred = torch.sigmoid(attn_pred)

        return seg, attn_fts.clone().detach(), attr_maps_raw, attn_weights, attn_pred
    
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
        # 假设 cam 形状是 (1, 1, 20, 20)

        cams.append(cam)
    cam = torch.mean(torch.cat(cams,0),0)
    # cam: (1, H, W)
    cam_min = cam.view(1, -1).min(dim=1, keepdim=True)[0].view(1, 1, 1)
    cam_max = cam.view(1, -1).max(dim=1, keepdim=True)[0].view(1, 1, 1)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
    #1 20 20
        # attention_map1 = F.interpolate(att_map, strided_size, mode='bilinear', align_corners=False)[:, 0, :,
        #                     :]
        # attention_map2 = F.interpolate(att_map, strided_up_size, mode='bilinear', align_corners=False)[:, 0,
        #                     :size[0], :size[1]]
        # strided_cam.append(attention_map1)
        # highres_cam.append(attention_map2)
    return cam