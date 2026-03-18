import os
import time
import torch
import numpy as np
from tqdm import tqdm
import os.path as osp
import torch.nn.functional as F
from kmeans_pytorch import kmeans
import datasets.voc as voc
import imageio
from clip_res import clip as clip_res 
from WeCLIP_model.resnet.resnet50_seg import Net_feature
import random
# import voc12.dataloader
# from misc import torchutils, imutils
# import net.resnet50_seg as resnet50_seg
from torch.utils.data import DataLoader

class_id_to_name = ['aeroplane','bicycle','bird','boat','bottle','bus','car','cat','chair','cow','diningtable','dog','horse','motorbike','person','pottedplant','sheep','sofa','train','tvmonitor']
def main(args,cfg):
    print(args,cfg)
    start_time = time.time()
    print('loading model.')
    # model, _ = clip_res.load("RN50x4", device='cuda')
    model = Net_feature()
    model.eval() 
    print(f'Model loaded in {time.time() - start_time:.2f} seconds')
    start_time = time.time()
    
    print('loading dataset.')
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
    print(f'Dataset loaded in {time.time() - start_time:.2f} seconds')
    start_time = time.time()
    print('loading feature:')
    tensor_feature = torch.load(osp.join(args.proto_save_dir,'tensor_feature.pt'))
    tensor_label = torch.load(osp.join(args.proto_save_dir,'tensor_label.pt'))
    print(f'Features loaded in {time.time() - start_time:.2f} seconds')
    start_time = time.time()
    print('loading name2id')
    name2id =np.load(osp.join(args.proto_save_dir,'name2id.npy'),allow_pickle = True).item()
    print(f'name2id loaded in {time.time() - start_time:.2f} seconds')
    start_time = time.time()
    id2name = {}
    # print(name2id)
    for key in name2id.keys():
        id2name[name2id[key]] = key
    cluster(args,cfg,tensor_feature,tensor_label,name2id,id2name,num_cluster=20,thres=0.2,tol=5)
    print(f'Clustering done in {time.time() - start_time:.2f} seconds')
    start_time = time.time()
    gather(args,cfg)
    print(f'Gather done in {time.time() - start_time:.2f} seconds')
    print('save done!')

def gather(args,cfg):
    centers = {}
    context = {}
    cluster_result_dir = cluster_result_dir = osp.join(args.proto_save_dir, 'cluster_result')
    for class_id in range(20):
        cluster_centers = torch.load(osp.join(cluster_result_dir, 'cluster_centers_' + str(class_id) + '.pt'))
        cluster_centers2 = torch.load(osp.join(cluster_result_dir, 'cluster_centers2_' + str(class_id) + '.pt'))
        centers[class_id] = cluster_centers.cpu()
        context[class_id] = cluster_centers2.cpu()
    torch.save(centers, os.path.join(cluster_result_dir,'class_ceneters'+'.pt'))
    torch.save(context, osp.join(cluster_result_dir,'class_context' + '.pt'))
        
    #  torch.save(tensor_feature,osp.join(args.proto_save_dir,'tensor_feature.pt'))
    # np.save(osp.join(args.proto_save_dir,'name2id.npy'),name2id)
    # cluster(feature_dir=os.path.join(args.feature_dir,'cam_feature'),mask_dir=args.cam_out_dir,ckpt_path=args.cam_weights_name)

def cluster(args,cfg,tensor_feature,tensor_label,name2id,id2name,num_cluster=20,thres=0.1,tol=5):
    # centers = {}
    # context = {}
    cluster_result_dir = osp.join(args.proto_save_dir, 'cluster_result')
    os.makedirs(cluster_result_dir,exist_ok = True)
    for class_id in range(20):
        # print(tensor_label[:, class_id])
        if(osp.exists(osp.join(cluster_result_dir, 'cluster_centers_' + str(class_id) + '.pt')) and osp.exists(osp.join(cluster_result_dir, 'cluster_centers2_' + str(class_id) + '.pt'))):
            continue
        print('now clustering:',class_id_to_name[class_id])
        img_selected = torch.nonzero(tensor_label[:, class_id])[:, 0].numpy()
        # print(img_selected)
        feature_selected = []
        feature_not_selected = []
        for idx in img_selected:
            name = id2name[idx]
            seg_mask = imageio.imread(osp.join('./results/train_aug/prediction',name[0]+'.png'))
            idx_label = tensor_label[idx]
            feature_map = tensor_feature[idx].permute(1, 2, 0)
            # print(feature_map.shape)
            size = feature_map.shape[:2]
            # print(size,seg_mask.shape)
            
            tag = (seg_mask == class_id+1)
            new_tag = torch.tensor(tag,dtype=torch.float)
            new_mask = F.interpolate(new_tag.unsqueeze(0).unsqueeze(0),size)[0]
            position_selected = new_mask > thres
            position_selected=position_selected.squeeze(0)
            position_not_selected = new_mask<= thres
            # print(position_selected,position_not_selected)
            position_not_selected=position_not_selected.squeeze(0)
            feature_selected.append(feature_map[position_selected])
            feature_not_selected.append(feature_map[position_not_selected])
        feature_selected = torch.cat(feature_selected, 0)
        feature_not_selected = torch.cat(feature_not_selected, 0)
        print(len(feature_selected))
        cluster_ids_x, cluster_centers = kmeans(X=feature_selected, num_clusters=num_cluster, distance='cosine',
                                                    device=torch.device('cuda:0'), tol=tol)
        torch.save(cluster_centers.cpu(), osp.join(cluster_result_dir, 'cluster_centers_' + str(class_id) + '.pt'))
        torch.save(cluster_ids_x.cpu(), osp.join(cluster_result_dir, 'cluster_ids_x_' + str(class_id) + '.pt'))

        del(cluster_centers)
        del(cluster_ids_x)
        del(feature_selected)
        print(len(feature_not_selected))
        if len(feature_not_selected)>=200000:
            L = feature_not_selected.size(0)
            num_to_keep = L // 2
            # 随机选择保留的下标
            indices_to_keep = torch.randperm(L)[:num_to_keep]
            # 在第 0 维上选择对应的行
            feature_not_selected = feature_not_selected[indices_to_keep]
            print('alread random drop:',len(feature_not_selected))
        cluster_ids_x2, cluster_centers2 = kmeans(X=feature_not_selected, num_clusters=num_cluster,
                                                      distance='cosine', device=torch.device('cuda:0'), tol=tol)

        torch.save(cluster_centers2.cpu(),osp.join(cluster_result_dir, 'cluster_centers2_' + str(class_id) + '.pt'))
        torch.save(cluster_ids_x2.cpu(), osp.join(cluster_result_dir, 'cluster_ids_x2_' + str(class_id) + '.pt'))
        del(cluster_centers2)
        del(cluster_ids_x2)
        del(feature_not_selected)
        # centers[class_id] = cluster_centers[:].cpu()
        # context[class_id] = cluster_centers2.cpu()
        print('class id: ', class_id, ', class name:', class_id_to_name[class_id])
        
    # torch.save(centers, os.path.join(cluster_result_dir,'class_ceneters'+'.pt'))
    # torch.save(context, osp.join(cluster_result_dir,'class_context' + '.pt'))