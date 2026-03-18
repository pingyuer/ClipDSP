import torch
import torch.nn as nn
import torch.nn.functional as F
from .segformer_head import SegFormerHead
import numpy as np
from clip import clip
from clip.clip_text import new_class_names, BACKGROUND_CATEGORY
from pytorch_grad_cam import GradCAM
from clip.clip_tool import generate_cam_label, generate_clip_fts, perform_single_voc_cam
import os
from torchvision.transforms import Compose, Normalize
from .Decoder.TransDecoder import DecoderTransformer
from WeCLIP_model.PAR import PAR




class CLIPcls(nn.Module):
    def __init__(self, num_classes=None, clip_model=None, embedding_dim=256, in_channels=512, dataset_root_path=None, device='cuda'):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim

        self.encoder, _ = clip.load(clip_model, device=device)

        for name, param in self.encoder.named_parameters():
            param.requires_grad=False

       
        self.fc = nn.Linear(768,num_classes)


    def get_param_groups(self):

        param_groups = [[], [], [], []]  # backbone; backbone_norm; cls_head; seg_head;

        for param in list(self.encoder.parameters()):
            param_groups[3].append(param)
        for param in list(self.fc.parameters()):
            param_groups[2].append(param)

        return param_groups
    


    def forward(self, img,  mode='train'):

        self.encoder.eval()
        h = img.shape[-2]
        w = img.shape[-1]
        embeding,_ = self.encoder.encode_image(img,h,w)
        embeding_cls = embeding[0].to(torch.float32)

        pred = self.fc(embeding_cls)
        if mode == 'train':
            return pred
        else:
            probs = torch.sigmoid(pred)
            return probs
        
