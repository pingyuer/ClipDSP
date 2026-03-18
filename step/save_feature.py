import os
import time
import torch
import numpy as np
from tqdm import tqdm
import os.path as osp
import torch.nn.functional as F
from kmeans_pytorch import kmeans
import datasets.voc as voc
from clip_res import clip as clip_res 
# import voc12.dataloader
# from misc import torchutils, imutils
# import net.resnet50_seg as resnet50_seg
from torch.utils.data import DataLoader
from WeCLIP_model.resnet.resnet50_seg import Net_feature

class_id_to_name = ['aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow','diningtable','dog','horse','motorbike','person','pottedplant','sheep','sofa','train','tvmonitor']

def main(args,cfg):
    # 
    print(args,cfg)
    dataset =  voc.VOC12SegDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split=args.feature_list,
        # stage='test',
        stage='val',
        aug=False,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    ) #img_name, image, label
    
    
    data_loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=False)
#-------------------------------------------------#
    print('loading model.')
    # model, _ = clip_res.load("RN50x4", device='cuda')
    model  = Net_feature()
    model.load_state_dict(torch.load('./res50_seg.pth'))
    model.cuda()
    model.eval()
    # print(model)
    # print(len(dataset))
    # print(dataset[1])
    name2id = dict()
    tensor_feature = {}
    tensor_label = torch.zeros(len(data_loader),20)
    for idx,data in tqdm(enumerate(data_loader)):
        name, inputs, labels, cls_labels = data
        # print(name,inputs.shape)
        image = inputs.cuda()
        cls_labels = cls_labels.cuda()
        with torch.no_grad():
            logits,feature = model(image,cls_labels)
            # feature = model.encode_image(image)
            # print(image.shape,feature.shape)
            # print(name)
            name2id[name]=idx
            feature = feature.squeeze(0).cpu()
            # print(feature.shape)
            tensor_feature[idx] = feature
            # print(cls_labels)
            # indices = [i for i, v in enumerate(cls_labels[0]) if v == 1]
            # print(cls_labels[0].shape)
            tensor_label[idx] = cls_labels[0]
            # print(indices)
            # print(feature.shape)
        # print(image.shape)
    os.makedirs(args.proto_save_dir,exist_ok = True )
    torch.save(tensor_feature,osp.join(args.proto_save_dir,'tensor_feature.pt'))
    torch.save(tensor_label,osp.join(args.proto_save_dir,'tensor_label.pt'))
    np.save(osp.join(args.proto_save_dir,'name2id.npy'),name2id)
# def save_feature(save_dir,ckpt_path,voc12_root):
#     model=resnet50_seg.Net_feature()
#     model.load_state_dict(torch.load(ckpt_path))
#     model.cuda()
#     model.eval()
 
#     dataset = voc12.dataloader.VOC12ClassificationDataset('voc12/train.txt',voc12_root=voc12_root)
#     data_loader = DataLoader(dataset,batch_size=1,shuffle=False,pin_memory=True,num_workers=12,drop_last=False)
#     print(len(data_loader))
#     tensor_logits = torch.zeros(len(data_loader),20)
#     tensor_label = torch.zeros(len(data_loader),20)
#     tensor_feature = {}
#     name2id = dict()
#     with torch.no_grad():
#         for i , pack in enumerate(tqdm(data_loader)):
#             img = pack['img'].cuda()
#             label = pack['label'].cuda()
#             # print(label.shape)
#             logits_32, feature =model(img, label)
#             name2id[pack['name'][0]] = i
#             # tensor_logits[]
#             tensor_feature [i] =feature[0].cpu()
#             tensor_label[i] = label[0]
 
#     os.makedirs(save_dir,exist_ok= True)
#     torch.save(tensor_feature,osp.join(save_dir,'tensor_feature.pt'))
#     torch.save(tensor_label,osp.join(save_dir,'tensor_label.pt'))
#     np.save(osp.join(save_dir,'name2id.npy'),name2id)
 
# def run(args):
#     save_feature(save_dir=os.path.join(args.feature_dir,'cam_feature'),ckpt_path=args.seg_weights_name + '.pth',voc12_root=args.voc12_root)