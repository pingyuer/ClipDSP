# import torch
# import torch.nn as nn
# from torch.backends import cudnn
# cudnn.enabled = True
# from torch.utils.data import DataLoader
# import torch.nn.functional as F

# import importlib

# from datasets.voc import VOC12SegDataset_pseudo,VOC12SegDataset
# from WeCLIP_model.resnet.resnet50_seg import Net
# import numpy as np
# from chainercv.datasets import VOCSemanticSegmentationDataset
# def calc_confusion_matrix(pred, label, num_classes):
#     """
#     计算语义分割混淆矩阵（confusion matrix）
#     参数:
#         pred: (H, W) 预测图（整数索引）
#         label: (H, W) 标签图（整数索引）
#         num_classes: 类别数量
#     返回:
#         confusion_matrix: (num_classes, num_classes) 混淆矩阵
#     """
#     mask = (label >= 0) & (label < num_classes)
#     hist = np.bincount(
#         num_classes * label[mask].astype(int) + pred[mask].astype(int),
#         minlength=num_classes ** 2,
#     ).reshape(num_classes, num_classes)
#     return hist
# from tqdm import tqdm
# from PIL import Image
# def get_strided_size(orig_size, stride):
#     return ((orig_size[0]-1)//stride+1, (orig_size[1]-1)//stride+1)

# def get_strided_up_size(orig_size, stride):
#     strided_size = get_strided_size(orig_size, stride)
#     return strided_size[0]*stride, strided_size[1]*stride
# def resize_label(labels,size):
#     new_labels = []
#     for label in labels:
#         label = label.float().numpy()
#         label = Image.fromarray(label).resize(size, resample=Image.NEAREST)
#         new_labels.append(np.array(label))
#     new_labels = torch.LongTensor(new_labels)
#     new_labels = new_labels.permute(0, 2, 1)
#     return new_labels

# def main(args,cfg):
#     model = Net().cuda()
#     # model = getattr(importlib.import_module(args.seg_network),'Net')()
#     train_dataset = VOC12SegDataset_pseudo(
#         root_dir=cfg.dataset.root_dir,
#         name_list_dir=cfg.dataset.name_list_dir,
#         split=cfg.train.split,
#         stage='train',
#         aug=True,
#         resize_range=cfg.dataset.resize_range,
#         rescale_range=cfg.dataset.rescale_range,
#         crop_size=cfg.dataset.crop_size,
#         img_fliplr=True,
#         ignore_index=cfg.dataset.ignore_index,
#         num_classes=cfg.dataset.num_classes,
#     )
    
#     val_dataset = VOC12SegDataset(
#         root_dir=cfg.dataset.root_dir,
#         name_list_dir=cfg.dataset.name_list_dir,
#         split=cfg.val.split,
#         stage='train',
#         aug=False,
#         ignore_index=cfg.dataset.ignore_index,
#         num_classes=cfg.dataset.num_classes,
#     )

#     # train_dataset = voc12.dataloader.VOC12SegmentationDataset(args.train_list,label_dir=args.sem_seg_out_dir, voc12_root=args.voc12_root,
#                                                             #   hor_flip=True, crop_size=args.seg_crop_size, crop_method="random", rescale=(0.5,1,1.5,2.0))
#     train_data_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=8,pin_memory=True, drop_last=True)

#     # val_dataset = voc12.dataloader.VOC12SegmentationDataset("voc12/train.txt",label_dir=args.sem_seg_out_dir,voc12_root=args.voc12_root,crop_size=None,crop_method="none")

#     val_loader = DataLoader(val_dataset,
#                             batch_size=1,
#                             shuffle=False,
#                             num_workers=8,
#                             pin_memory=False,
#                             drop_last=False)
#     model =  Net().cuda()
#     param_groups = model.trainable_parameters()


#     model.train()

#     optimizer = torch.optim.Adam(
#         params=[{'params': param_groups[0],'lr':1e-4,'weight_decay':5e-5,},{'params':param_groups[1],'lr':1e-03,'weight_decay':1e-4,},
#         ],
#     )
#     total_epochs = 5
#     scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.1)
#     model = torch.nn.DataParallel(model).cuda()
#     model.train()
#     # avg_meter = pyutils.AverageMeter()
#     ce = nn.CrossEntropyLoss(ignore_index=cfg.dataset.ignore_index)
#     for ep in range(total_epochs):
#         running_loss = 0.0
#         loader_iter = iter(train_data_loader)
#         # pbar = tqdm(range(1,len(train_data_loader)+1),total=len(train_data_loader),dynamic_ncols=True,)
#         pbar = tqdm(range(1, len(train_data_loader) + 1), total=len(train_data_loader), dynamic_ncols=True)
#         for iteration,_ in enumerate(pbar):
#             optimizer.zero_grad()
#             try:
#                 pack = next(loader_iter)
#             except:
#                 loader_iter = iter(train_data_loader)
#                 pack = next(loader_iter)
#             img_name, image, label, cls_label = pack
#             img  = image.cuda()
#             label_seg = label.cuda()
#             label_cls = cls_label.cuda()
#             # img = pack['img'].cuda(non_blocking=True)
#             # label_seg = pack['label'].long().cuda(non_blocking=True)
#             # label_cls = pack['label_cls'].cuda(non_blocking=True)

#             # logits = model(img , label_cls)
#             logits = model(img)
#             B, C, H, W = logits.shape

#             label_seg = resize_label(label_seg.cpu(),size = logits.shape[-2:]).cuda()
#             label_ = label_seg.clone()
#             label_[label_ == 255] = 0


#             loss_cross_en = ce(logits,label_)

#             loss = loss_cross_en

#             loss.backward()
#             optimizer.step()
#             # print(f"Learning rate: {optimizer.param_groups[0]['lr']}")
#             running_loss += loss.item()
#             avg_loss = running_loss / (iteration + 1)
#             pbar.set_postfix({
#                 'epoch': f"{ep + 1}/{total_epochs}",
#                 'avg_loss': f"{avg_loss:.4f}"
#             })
#             # avg_meter.add({'loss_pcl': loss_pcl.item()})
#             # print({'loss_cross_en': loss_cross_en.item()})
#             # pbar.set_description(f"[{ep + 1}/{total_epochs}] "
#             #                  f"PCL: [{avg_meter.pop('loss_pcl'):.4f}]")
#             # pbar.set_description(f"[{ep + 1}/{total_epochs}] "
#             #                  f"PCL: [{avg_meter.pop('loss_cross_en'):.4f}]")
       
#         model.eval()
#         confusion = np.zeros((cfg.dataset.num_classes, cfg.dataset.num_classes), dtype=np.int64)
#         with torch.no_grad():
#             for val_pack in tqdm(val_loader, desc='Validation', dynamic_ncols=True):
#                 img_name, image, label, cls_label = val_pack
#                 image = image.cuda()
#                 label = label.cpu()
#                 logits = model(image)
#                 preds = torch.argmax(logits, dim=1).cpu().numpy()
#                 label_seg = resize_label(label,size = logits.shape[-2:])
#                 label_ = label_seg.clone()
#                 label_[label_ == 255] = 0
#                 label_ = label_.cpu().numpy()
#                 for lt, lp in zip(label_, preds):
#                     confusion += calc_confusion_matrix(lp, lt, cfg.dataset.num_classes)
        
#         iu = np.diag(confusion) / (confusion.sum(axis=1) + confusion.sum(axis=0) - np.diag(confusion) + 1e-10)
#         miou = np.nanmean(iu)
#         print(f"[Epoch {ep + 1}] mIoU: {miou:.4f}")
#         scheduler.step()
#         model.train()
       

#     torch.save(model.module.state_dict(), 'seg_weight.pth')
#     torch.cuda.empty_cache()


import torch
import torch.nn as nn
from torch.backends import cudnn
cudnn.enabled = True
from torch.utils.data import DataLoader
import torch.nn.functional as F

import importlib

from datasets.voc import VOC12SegDataset_pseudo,VOC12SegDataset
from WeCLIP_model.resnet.resnet50_seg import Net
import numpy as np
from chainercv.datasets import VOCSemanticSegmentationDataset
from PIL import Image
from tqdm import tqdm
from chainercv.evaluations import calc_semantic_segmentation_confusion
def get_strided_size(orig_size, stride):
    return ((orig_size[0]-1)//stride+1, (orig_size[1]-1)//stride+1)
def get_strided_up_size(orig_size, stride):
    strided_size = get_strided_size(orig_size, stride)
    return strided_size[0]*stride, strided_size[1]*stride
def resize_label(labels,size):
    new_labels = []
    for label in labels:
        label = label.float().numpy()
        label = Image.fromarray(label).resize(size, resample=Image.NEAREST)
        new_labels.append(np.array(label))
    new_labels = torch.LongTensor(new_labels)
    return new_labels

def main(args,cfg):
    # model = getattr(importlib.import_module(args.seg_network),'Net')()
    model = Net()
    # train_dataset = VOC12SegDataset_pseudo(
    #     root_dir=cfg.dataset.root_dir,
    #     name_list_dir=cfg.dataset.name_list_dir,
    #     split=cfg.train.split,
    #     stage='train',
    #     aug=True,
    #     resize_range=cfg.dataset.resize_range,
    #     rescale_range=cfg.dataset.rescale_range,
    #     crop_size=cfg.dataset.crop_size,
    #     img_fliplr=True,
    #     ignore_index=cfg.dataset.ignore_index,
    #     num_classes=cfg.dataset.num_classes,
    # )
    train_dataset = VOC12SegDataset_pseudo(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split=cfg.train.split,
        stage='train',
        aug=True,
        resize_range=cfg.dataset.resize_range,
        rescale_range=cfg.dataset.rescale_range,
        crop_size=cfg.dataset.crop_size,
        img_fliplr=True,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    )
    val_dataset = VOC12SegDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split='val',
        stage='train',
        aug=False,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    )

    train_data_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=8,pin_memory=True, drop_last=True)

    

    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            num_workers=8,
                            pin_memory=False,
                            drop_last=False)

    param_groups = model.trainable_parameters()
    optimizer = torch.optim.Adam(
    params=[{'params': param_groups[0],'lr':5e-06,'weight_decay':1e-4,},{'params':param_groups[1],'lr':1e-04,'weight_decay':1e-4,},

    ],
    )
    total_epochs = 5
    model = torch.nn.DataParallel(model).cuda()
    model.train()
    # avg_meter = pyutils.AverageMeter()
    ce = nn.CrossEntropyLoss()
    for ep in range(total_epochs):
        running_loss = 0.0
        loader_iter = iter(train_data_loader)
        pbar = tqdm(range(1,len(train_data_loader)+1),total=len(train_data_loader),dynamic_ncols=True,)

        for iteration,_ in enumerate(pbar):
            optimizer.zero_grad()
            try:
                pack = next(loader_iter)
            except:
                loader_iter = iter(train_data_loader)
                pack = next(loader_iter)
            img_name, image, label, cls_label = pack
            img = image.cuda(non_blocking=True)
            label_seg = label.long().cuda(non_blocking=True)
            label_cls = cls_label.cuda(non_blocking=True)

            logits = model(img , label_cls)

            B, C, H, W = logits.shape


            label_seg = resize_label(label_seg.cpu(),size = logits.shape[-2:]).cuda()
            label_ = label_seg.clone()
            label_[label_ == 255] = 0

            # given_labels = torch.full(size = (B,C,H,W),fill_value=args.eps/(C-1)).cuda()
            # print(given_labels.shape)
            # print(torch.unsqueeze(label_, dim=1).shape)
            # given_labels.scatter_(dim=1, index=torch.unsqueeze(label_, dim=1), value=1 - args.eps)

            # given_labels = torch.full(size = (B,C,H,W),fill_value=1e-5).cuda()
            # given_labels.scatter_(dim=1, index=torch.unsqueeze(label_, dim=1), value=1.0)
            # loss_pcl = balance_cross_entropy(logits,label_seg,given_labels)
            loss_cross_en = ce(logits,label_)
            loss = loss_cross_en

            loss.backward()
            running_loss += loss.item()
            avg_loss = running_loss / (iteration+1)
            pbar.set_postfix({'epoch': f"{ep + 1}/{total_epochs}",'avg_loss': f"{avg_loss:.4f}"})
            optimizer.step()
            # avg_meter.add({'loss_pcl': loss_pcl.item()})
            # avg_meter.add({'loss_cross_en': loss_cross_en.item()})
            # pbar.set_description(f"[{ep + 1}/{total_epochs}] "
            #                  f"PCL: [{avg_meter.pop('loss_pcl'):.4f}]")
            # pbar.set_description(f"[{ep + 1}/{total_epochs}] "
            #                  f"PCL: [{avg_meter.pop('loss_cross_en'):.4f}]")
        with torch.no_grad():
            model.eval()
            dataset = VOCSemanticSegmentationDataset(split='val',data_dir=cfg.dataset.root_dir,)
            labels = []
            preds = []
            for i,pack in enumerate(tqdm(val_loader)):
                img_name, image, label, cls_label = pack
                img = image.cuda(non_blocking=True)
                label_seg = label.long().cuda(non_blocking=True)
                label_cls = cls_label.cuda(non_blocking=True)
                # img = pack['img']
                # label_cls = pack['label_cls'][0]
                # img = img.cuda()
                logits = model(img, label_cls)
                size = img.shape[-2:]
                strided_up_size = get_strided_up_size(size, 16)

                valid_cat = torch.nonzero(label_cls)[:, 0].cpu()
                keys = np.pad(valid_cat + 1, (1, 0), mode='constant')

                logit_up = F.interpolate(logits, strided_up_size, mode='bilinear', align_corners=False)
                logit_up = logit_up[0, :, :size[0], :size[1]]

                logit_up = F.softmax(logit_up, dim=0)[keys].cpu().numpy()

                cls_labels = np.argmax(logit_up, axis=0)
                cls_labels = keys[cls_labels]

                preds.append(cls_labels.copy())

                gt_label = dataset.get_example_by_keys(i, (1,))[0]

                labels.append(gt_label.copy())

            confusion = calc_semantic_segmentation_confusion(preds, labels)

            gtj = confusion.sum(axis=1)
            resj = confusion.sum(axis=0)
            gtjresj = np.diag(confusion)
            denominator = gtj + resj - gtjresj
            iou = gtjresj / denominator

            print(f'[{ep + 1}/{total_epochs}] miou: {np.nanmean(iou):.4f}')
            model.train()
    torch.save(model.module.state_dict(), './res50_seg.pth')
    torch.cuda.empty_cache()