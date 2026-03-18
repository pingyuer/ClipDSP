import torch
import torch.nn as nn
import torch.nn.functional as F
from .segformer_head import SegFormerHead
import numpy as np
import clip
from clip.clip_text import new_class_names, BACKGROUND_CATEGORY,new_class_names2
from pytorch_grad_cam import GradCAM
from clip.clip_tool import generate_cam_label, generate_clip_fts, perform_single_voc_cam, perform_single_voc_lpcam
import os
from torchvision.transforms import Compose, Normalize
from .Decoder.TransDecoder import DecoderTransformer
from WeCLIP_model.PAR import PAR
from WeCLIP_model.resnet.resnet50_seg import Net_feature



def Normalize_clip():
    return Compose([
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


def reshape_transform(tensor, height=28, width=28):
    tensor = tensor.permute(1, 0, 2)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result



def zeroshot_classifier(classnames, templates, model):
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates] #format with class
            texts = clip.tokenize(texts).cuda() #tokenize
            class_embeddings = model.encode_text(texts) #embed with text encoder
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights.t()


def _refine_cams(ref_mod, images, cams, valid_key,ret_cam = False):
    images = images.unsqueeze(0)
    cams = cams.unsqueeze(0)

    refined_cams = ref_mod(images.float(), cams.float())
    
    refined_label = refined_cams.argmax(dim=1)
    probs = F.softmax(refined_cams, dim=1)
    # refined_label = cams.argmax(dim=1)
    eps = 1e-8
    entropy_map = -(probs * (probs + eps).log()).sum(dim=1, keepdim=False)
    refined_label = valid_key[refined_label]
    if ret_cam == False:
        return refined_label.squeeze(0),entropy_map
    else:
        return refined_label.squeeze(0),entropy_map,refined_cams


class WeCLIP(nn.Module):
    def __init__(self, num_classes=None, clip_model=None, embedding_dim=256, in_channels=512, dataset_root_path=None, device='cuda'):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.encoder, _ = clip.load(clip_model, device=device)

        for name, param in self.encoder.named_parameters():
            if "11" not in name:
                param.requires_grad=False

        for name, param in self.encoder.named_parameters():
            print(name, param.requires_grad)

        self.in_channels = in_channels

        self.decoder_fts_fuse = SegFormerHead(in_channels=self.in_channels,embedding_dim=self.embedding_dim,
                                              num_classes=self.num_classes, index=11)
        self.decoder = DecoderTransformer(width=self.embedding_dim, layers=3, heads=8, output_dim=self.num_classes)

        self.bg_text_features = zeroshot_classifier(BACKGROUND_CATEGORY, ['a clean origami {}.'], self.encoder)
        self.fg_text_features = zeroshot_classifier(new_class_names2, ['a clean origami {}.'], self.encoder)

        self.target_layers = [self.encoder.visual.transformer.resblocks[-1].ln_1]
        self.grad_cam = GradCAM(model=self.encoder, target_layers=self.target_layers, reshape_transform=reshape_transform)
        self.root_path = os.path.join(dataset_root_path, 'SegmentationClassAug')
        self.cam_bg_thres = 1
        self.encoder.eval()
        self.par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
        self.iter_num = 0
        self.require_all_fts = True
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
    


    def forward(self, img, cls_label, cluster_centers=None,cluster_context = None,img_names='2007_000032', mode='train',tag = None,cfg = None):
        cam_list = []
        cam_list_lp = []
        entropy_grad_list = []
        entropy_pt_list = []
        b, c, h, w = img.shape
        self.encoder.eval()
        self.iter_num += 1

        fts_all, attn_weight_list = generate_clip_fts(img, self.encoder, require_all_fts=True)

        fts_all_stack = torch.stack(fts_all, dim=0) # (11, hw, b, c)
        attn_weight_stack = torch.stack(attn_weight_list, dim=0).permute(1, 0, 2, 3)
        if self.require_all_fts==True:
            cam_fts_all = fts_all_stack[-1].unsqueeze(0).permute(2, 1, 0, 3) #(1, hw, 1, c)
        else:
            cam_fts_all = fts_all_stack.permute(2, 1, 0, 3)

        all_img_tokens = fts_all_stack[:, 1:, ...]
        img_tokens_channel = all_img_tokens.size(-1)
        all_img_tokens = all_img_tokens.permute(0, 2, 3, 1)
        all_img_tokens = all_img_tokens.reshape(-1, b, img_tokens_channel, h//16, w //16) #(11, b, c, h, w)


        fts = self.decoder_fts_fuse(all_img_tokens)
        attn_fts = fts.clone()
        _, _, fts_h, fts_w = fts.shape
        
        seg, seg_attn_weight_list = self.decoder(fts)
        
        f_b, f_c, f_h, f_w = attn_fts.shape
        attn_fts_flatten = attn_fts.reshape(f_b, f_c, f_h*f_w)
        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)
        attn_pred = torch.sigmoid(attn_pred)

        for i, img_name in enumerate(img_names):
            img_path = os.path.join(self.root_path, str(img_name)+'.png')
            img_i = img[i]
            cls_label_i = cls_label[i]
            cam_fts = cam_fts_all[i]
            cam_attn = attn_weight_stack[i]
            seg_attn = attn_pred.unsqueeze(0)[:, i, :, :]
            
            if self.iter_num > 15000 or mode=='val': #15000
                require_seg_trans = True
            else:
                require_seg_trans = False
            if (cfg is not None):
                cam_refined_list, cam_refined_list_lp,keys, w, h = perform_single_voc_lpcam(img_path, img_i,cls_label_i, cam_fts, cam_attn, seg_attn,
                                                                   self.bg_text_features, self.fg_text_features,
                                                                   self.grad_cam,
                                                                   resnet=self.resnet,
                                                                   cluster_centers=cluster_centers,
                                                                   cluster_context=cluster_context,
                                                                   mode=mode,
                                                                   require_seg_trans=require_seg_trans,cfg=cfg,name=img_name)
            else:
                cam_refined_list, cam_refined_list_lp,keys, w, h = perform_single_voc_lpcam(img_path, img_i,cls_label_i, cam_fts, cam_attn, seg_attn,
                                                                   self.bg_text_features, self.fg_text_features,
                                                                   self.grad_cam,
                                                                   resnet=self.resnet,
                                                                   cluster_centers=cluster_centers,
                                                                   cluster_context=cluster_context,
                                                                   mode=mode,
                                                                   require_seg_trans=require_seg_trans)

            cam_dict = generate_cam_label(cam_refined_list, keys, w, h)
            cam_dict_lp = generate_cam_label(cam_refined_list_lp, keys, w, h)
            cams = cam_dict['refined_cam'].cuda()
            cams_lp = cam_dict_lp['refined_cam'].cuda()
            bg_score = torch.pow(1 - torch.max(cams, dim=0, keepdims=True)[0], self.cam_bg_thres).cuda()
            bg_score_lp = torch.pow(1 - torch.max(cams_lp, dim=0, keepdims=True)[0],self.cam_bg_thres).cuda()
            cams = torch.cat([bg_score, cams], dim=0).cuda()
            cams_lp = torch.cat([bg_score_lp, cams_lp], dim=0).cuda()
            # cams_merge = (cams+cams_lp)/2
            # if(cfg is not None):
            #     torch.save(cams.cpu(),os.path.join(cfg.clip_cam_dir, str(img_name) + '.pt'))
            #     torch.save(cams_lp.cpu(),os.path.join(cfg.pt_cam_dir, str(img_name) + '.pt'))
            #     torch.save(cams_merge.cpu(),os.path.join(cfg.merge_cam_dir, str(img_name) + '.pt'))
            valid_key = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
            # valid_key_lp = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
            valid_key = torch.from_numpy(valid_key).cuda()
            # cams_gather = (cams+cams_lp)/2
            with torch.no_grad():
                # cam_labels = _refine_cams(self.par, img[i], cams, valid_key)
                cam_labels_lp,entropy_pt,ref_cam = _refine_cams(self.par, img[i], cams_lp, valid_key,ret_cam=True)
                cam_labels,entropy_grad,ref_ptcam = _refine_cams(self.par, img[i], cams, valid_key,ret_cam=True)
                
                if(cfg is not None):
                    # print(entropy_grad.shape)
                    torch.save(entropy_pt.cpu(),os.path.join(cfg.entropypt_dir, str(img_name) + '.pt'))
                    torch.save(entropy_grad.cpu(),os.path.join(cfg.entropyclip_dir, str(img_name) + '.pt'))
                    torch.save(ref_cam.cpu(),os.path.join(cfg.ref_cam_dir, str(img_name) + '.pt'))
                    torch.save(ref_ptcam.cpu(),os.path.join(cfg.ref_ptcam_dir, str(img_name) + '.pt'))
            cam_list.append(cam_labels)
            cam_list_lp.append(cam_labels_lp)
            entropy_grad_list.append(entropy_grad)
            entropy_pt_list.append(entropy_pt)
        all_cam_labels = torch.stack(cam_list, dim=0)
        all_cam_labels_lp = torch.stack(cam_list_lp,dim = 0)
        all_entropy_grad = torch.stack(entropy_grad_list,dim=0)
        all_entropy_pt = torch.stack(entropy_pt_list,dim = 0)
        if tag == 'double':
            return seg, all_cam_labels,all_cam_labels_lp, attn_pred,all_entropy_grad,all_entropy_pt
        else:
            return seg, all_cam_labels,all_cam_labels_lp, attn_pred

        
