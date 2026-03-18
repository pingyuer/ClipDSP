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
from WeCLIP_model.resnet.resnet50_seg import Net_feature
# import voc12.dataloader
# from misc import torchutils, imutils
# import net.resnet50_seg as resnet50_seg
from torch.utils.data import DataLoader

class_id_to_name = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
                    'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train',
                    'tvmonitor']

def get_strided_size(orig_size, stride):
    return ((orig_size[0]-1)//stride+1, (orig_size[1]-1)//stride+1)

def get_strided_up_size(orig_size, stride):
    strided_size = get_strided_size(orig_size, stride)
    return strided_size[0]*stride, strided_size[1]*stride
# def make_lpcam(feature_dir, pt_mask_out_dir, ckpt_path, voc12_root, list_name='voc12/train.txt'):
def make_lpcam(args,cfg,dataset,model,scales=[1,1.5,2,2.5,3]):
    # feature_dir=os.path.join(args.feature_dir,'cam_feature')
    # feature_dir=os.path.join(args.feature_dir,'cam_feature')
    cluster_result_dir = osp.join(args.proto_save_dir, 'cluster_result')
    pt_mask_out_dir=args.pt_mask_out_dir
    os.makedirs(pt_mask_out_dir,exist_ok=True)
    
    cluster_centers = torch.load(osp.join(cluster_result_dir,'class_ceneters'+'.pt'))
    cluster_context = torch.load(osp.join(cluster_result_dir,'class_context' + '.pt'))

    data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=20, drop_last=False)
    # start_time = time.time()
    # last_time = start_time
    with torch.no_grad():
        # print(f"[Time] Data loading start: {time.time() - last_time:.2f}s")
        # last_time = time.time()
        for i, data in enumerate(tqdm(data_loader)):
            name, inputs, labels, cls_labels = data
            cls_labels = cls_labels.cuda()
            # print(name,inputs.shape,labels.shape,cls_labels.shape)
            # print(cls_labels)
            valid_cat = np.array([i for i, v in enumerate(cls_labels[0]) if v > 0])
            # print(valid_cat)
            
            # valid_cat = torch.nonzero(cls_labels)[:, 0].numpy()
            # print(cls_labels,valid_cat)
            # if osp.exists(os.path.join(cam_out_dir, img_name+'.npy')):
            #     continue
            size = inputs.shape[2:]
            # print(size)
            strided_size = get_strided_size(size, 4)
            # print(strided_size)
            strided_up_size = get_strided_up_size(size, 16)
            # print(strided_up_size)
            features = []
            inputs = inputs.cuda()
            # print(f"[Time] Inputs moved to GPU: {time.time() - last_time:.2f}s")
            # last_time = time.time()
            inputs_flip = inputs.flip(-1)
            combined_input = torch.cat([inputs, inputs_flip], dim=0)
            strided_cams = []
            highres_cams = []
            # print(combined_input.shape)
            for sca in scales:
                scaled_input = F.interpolate(combined_input, scale_factor=sca, mode='bilinear', align_corners=False)
                # print(scaled_input.shape)
                feature = model(scaled_input,cls_labels)
                features.append((feature[0] + feature[1].flip(-1)))
                # print(feature.shape)
            # print(f"[Time] Multi-scale feature extraction: {time.time() - last_time:.2f}s")
            # last_time = time.time()
            # for img in imgs:
            for class_id in valid_cat:
                strided_cam = []
                highres_cam = []
                cluster_feature = cluster_centers[class_id].cuda()
                context_feature = cluster_context[class_id].cuda()
                for feature in features:
                    h, w = feature.shape[1], feature.shape[2]
                    
                    att_maps = []
                    for j in range(cluster_feature.shape[0]):
                        cluster_feature_here = cluster_feature[j].repeat(h, w, 1)
                        feature_here = feature.permute((1, 2, 0)).reshape(h, w, 2048)
                        attention_map = F.cosine_similarity(feature_here, cluster_feature_here, 2).unsqueeze(0).unsqueeze(0)
                        att_maps.append(attention_map)
                    # att_map = torch.max(torch.cat(att_maps, 0), 0, keepdim=True)[0].cuda()
                    #                     att_map = torch.mean(torch.cat(att_maps,0),0,keepdim=True).cuda()
                    #                     print(att_map.shape)
                    sort_result = torch.sort(torch.cat(att_maps, 0), dim=0,descending=True)[0]
                    kk = 20
                    sort_top_k = sort_result[:kk]
                    sort_top_10 = sort_result[:10]
                    sort_top_15 = sort_result[:15]
                    sort_top_5 = sort_result[:5]
                    att_map = torch.mean(sort_top_k, 0, keepdim=True)
                    att_map_15 = torch.mean(sort_top_15,0, keepdim=True)
                    att_map_10 = torch.mean(sort_top_10,0, keepdim=True)
                    att_map_5 = torch.mean(sort_top_5,0,keepdim=True)
                    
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
                        context_sort_top_5 = sort_result_context[:5]
                        context_attmap = torch.mean(context_sort_top_k,0)
                        context_attmap_15 = torch.mean(context_sort_top_15,0)
                        context_attmap_10 = torch.mean(context_sort_top_10,0)
                        context_attmap_5 = torch.mean(context_sort_top_5, 0)

                        att_map_10_10 = F.relu(att_map_10-context_attmap_10)
                        att_map_15_15 = F.relu(att_map_15-context_attmap_15)
                        att_map_5_5 = F.relu(att_map_5-context_attmap_5)
                        att_map_20_20 = F.relu(att_map-context_attmap)
                        att_map = (att_map_10_10+att_map_15_15+att_map_20_20)/3
                    attention_map1 = F.interpolate(att_map, strided_size, mode='bilinear', align_corners=False)[:, 0, :,
                                     :]
                    attention_map2 = F.interpolate(att_map, strided_up_size, mode='bilinear', align_corners=False)[:, 0,
                                     :size[0], :size[1]]
                    strided_cam.append(attention_map1)
                    highres_cam.append(attention_map2)
                strided_cam = torch.mean(torch.cat(strided_cam, 0), 0)
                highres_cam = torch.mean(torch.cat(highres_cam, 0), 0)
                strided_cam = strided_cam / torch.max(strided_cam)
                highres_cam = highres_cam / torch.max(highres_cam)
                strided_cams.append(strided_cam.unsqueeze(0))
                highres_cams.append(highres_cam.unsqueeze(0))
            # print(f"[Time] Attention maps computed for image {name[0]}: {time.time() - last_time:.2f}s")
            # last_time = time.time()
            strided_cams = torch.cat(strided_cams, 0).cpu()
            highres_cams = torch.cat(highres_cams, 0).cpu()
            os.makedirs(pt_mask_out_dir, exist_ok=True)
            # print(strided_cams.shape)
            # print(highres_cams.shape)
            np.save(os.path.join(pt_mask_out_dir, name[0]+'.npy'),
                    {"keys": valid_cat, "cam": strided_cams, "high_res": highres_cams})        
            # print(f"[Time] Saved output for {name[0]}: {time.time() - last_time:.2f}s")
            # last_time = time.time()
def main(args,cfg):
    
    dataset =  voc.VOC12SegDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split='val',
        # stage='test',
        stage='val',
        aug=False,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    ) #img_name, image, label
    print('dataset load done')
    # model, _ = clip_res.load("RN50x4", device='cuda')
    model = Net_feature()
    model.load_state_dict(torch.load('./res50_seg.pth'))
    model.cuda()
    model.eval()
    print('model prepare done!')
    make_lpcam(args,cfg,dataset,model,scales=[0.5,1,1.5,2])
    print('make proto_cam done!')
    # print(f"[Time] Total elapsed time: {time.time() - start_time:.2f}s")
