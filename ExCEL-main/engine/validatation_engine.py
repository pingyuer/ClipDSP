from utils.pyutils import AverageMeter, format_tabs
import torch
from tqdm import tqdm
from utils import evaluate
import numpy as np
import torch.nn.functional as F
from datasets import voc, coco
from utils import  evaluate
import os
from utils.seco.utils.camutils import cam_to_label,multi_scale_cam2
from PIL import Image
from tqdm import tqdm
from utils.affutils import refine_cams_with_aff, refine_cams_with_bkg_weclip,refine_cams_with_aff_pt, refine_cams_with_bkg_weclip_pt,refine_cams_with_aff_seco
from model.model_excel_pt import get_lpcam_voc
import torchvision.transforms.functional as TF
def build_validation(model=None, par=None, val_loader=None, device='cuda', num_classes=21):

    gts, aff_pseudo, preds, sms_attr_aff = [], [], [], [] 

    model.eval()
    avg_meter = AverageMeter()
    with torch.no_grad():
        for _, data in tqdm(enumerate(val_loader), total=len(val_loader), ncols=100, ascii=" >="):
            name, inputs, labels, cls_labels = data
            inputs  = F.interpolate(inputs, size=[320, 320], mode='bilinear', align_corners=False)

            inputs = inputs.to(device, non_blocking=True)
            cls_labels = cls_labels.to(device, non_blocking=True)

            segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs)
            # attr_maps_raw = cure_attr_map(model,inputs, ex_feats=fts_diver)

            resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)

            for i, attr_map in enumerate(attr_maps_raw):
                cls_label = cls_labels[i]
                attn_weight = attn_weights[:,i,...]
                seg_attn = attn_pred[i,...].unsqueeze(0)
                refined_attr_maps, cls_lst = refine_cams_with_aff(attr_map, attn_weight, cls_label, size=inputs.shape[2:], seg_attn=seg_attn, caa_thre=0.75)
                attr_aff_labels,_ = refine_cams_with_bkg_weclip(refined_attr_maps, inputs[i], cls_lst, par, labels.shape[-2:])

            sms_attr_aff += list(attr_aff_labels.cpu().numpy().astype(np.int16))        
            preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
            gts += list(labels.cpu().numpy().astype(np.int16))

    attr_aff_score = evaluate.scores(gts, sms_attr_aff, num_classes=num_classes)
    seg_score = evaluate.scores(gts, preds, num_classes=num_classes)
    model.train()

    class_lst = voc.class_list if num_classes==21 else coco.class_list
    tab_results = format_tabs([attr_aff_score,seg_score], name_list=["Attr_aff_Pseudo","Seg_Preds"], cat_list=class_lst)

    return tab_results

def build_validation_pt(model=None,resnet=None,cluster_centers=None,cluster_context =None,par=None, val_loader=None, device='cuda', num_classes=21,args=None):

    gts, aff_pseudo, preds, sms_attr_aff ,pt_sms_attr_aff= [], [], [], [] ,[]   

    model.eval()
    avg_meter = AverageMeter()
    with torch.no_grad():
        for _, data in tqdm(enumerate(val_loader), total=len(val_loader), ncols=100, ascii=" >="):
            name, inputs, labels, cls_labels = data
            inputs  = F.interpolate(inputs, size=[320, 320], mode='bilinear', align_corners=False)

            inputs = inputs.to(device, non_blocking=True)
            cls_labels = cls_labels.to(device, non_blocking=True)

            segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs)
            # attr_maps_raw = cure_attr_map(model,inputs, ex_feats=fts_diver)
            resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)
                    
            one_batch_list = []
            for i, img_name in enumerate(name):
                cam_one_pic_list = []
                img_i = inputs[i]
                cls_label_i = cls_labels[i]
                flip_img = inputs.flip(-1)
                features = []
                combined_input = torch.cat([inputs, flip_img], dim=0)
                label_list = torch.nonzero(cls_label_i, as_tuple=False).squeeze(-1).tolist()
                for sca in [1]:
                    scaled_input = F.interpolate(combined_input, scale_factor=sca, mode='bilinear', align_corners=False)
                    # print(scaled_input.shape)
                    feature = resnet(scaled_input,cls_label_i)
                    features.append((feature[0] + feature[1].flip(-1)))
                for idx, label in enumerate(label_list):
                    lpcam = get_lpcam_voc(img_i,label,features,cluster_centers,cluster_context).detach()
                    cam_one_pic_list.append(lpcam)
                cam_one_pic = torch.stack(cam_one_pic_list,dim=1).squeeze(0)
                one_batch_list.append(cam_one_pic)
            for i, attr_map in enumerate(attr_maps_raw):
                cls_label = cls_labels[i]
                attn_weight = attn_weights[:,i,...]
                seg_attn = attn_pred[i,...].unsqueeze(0)
                refined_attr_maps, refined_pt_maps,cls_lst  = refine_cams_with_aff_pt(attr_map,one_batch_list[i], attn_weight, cls_label, size=inputs.shape[2:], seg_attn=seg_attn, caa_thre=0.79,args=args,name=name)
                attr_aff_labels, ref_gradcam ,pt_cam_labels,ref_ptcam = refine_cams_with_bkg_weclip_pt(refined_attr_maps,refined_pt_maps,inputs[i], cls_lst, par,  labels.shape[-2:],wo_argmax=True)
                if args is not None:
                    # print(attr_aff_labels.shape,pt_cam_labels.shape)
                    print(ref_gradcam.shape)
                    torch.save(ref_gradcam.squeeze(0).cpu(),os.path.join(args.ref_gradcam_dir,name[0]+'.pt'))
                    torch.save(ref_ptcam.squeeze(0).cpu(),os.path.join(args.ref_ptcam_dir,name[0]+'.pt'))
                    # torch.save(ref_gradcam.squeeze(0).cpu(),os.path.join(args.excel_mask_out_dir,name[0]+'.pt'))
                    # torch.save(pt_cam_labels.squeeze(0).cpu(),os.path.join(args.pt_mask_out_dir,name[0]+'.pt'))
                    attr_aff_img = Image.fromarray(attr_aff_labels.squeeze(0).cpu().numpy().astype(np.uint8))
                    attr_aff_img.save(os.path.join(args.excel_mask_out_dir, 'COCO_train2014_'+name[0] + '.png'))

                    pt_cam_img = Image.fromarray(pt_cam_labels.squeeze(0).cpu().numpy().astype(np.uint8))
                    pt_cam_img.save(os.path.join(args.pt_mask_out_dir, name[0] + '.png'))
            sms_attr_aff += list(attr_aff_labels.cpu().numpy().astype(np.int16))        
            pt_sms_attr_aff += list(pt_cam_labels.cpu().numpy().astype(np.int16))  
            preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
            gts += list(labels.cpu().numpy().astype(np.int16))

    attr_aff_score = evaluate.scores(gts, sms_attr_aff, num_classes=num_classes)
    pt_attr_aff_score = evaluate.scores(gts, pt_sms_attr_aff, num_classes=num_classes)
    seg_score = evaluate.scores(gts, preds, num_classes=num_classes)

    model.train()

    class_lst = voc.class_list if num_classes==21 else coco.class_list
    tab_results = format_tabs([attr_aff_score,seg_score,pt_attr_aff_score], name_list=["Attr_aff_Pseudo","Seg_Preds","PT Attr_aff_Pseudo"], cat_list=class_lst)

    return tab_results

def build_validation_seco(model=None,seco_net=None,par=None, val_loader=None, device='cuda', num_classes=21,args=None):

    gts, aff_pseudo, preds, sms_attr_aff ,pt_sms_attr_aff= [], [], [], [] ,[]   
    count =0 
    model.eval()
    avg_meter = AverageMeter()
    with torch.no_grad():
        for _, data in tqdm(enumerate(val_loader), total=len(val_loader), ncols=100, ascii=" >="):
            name, inputs, labels, cls_labels = data
            inputs  = F.interpolate(inputs, size=[320, 320], mode='bilinear', align_corners=False)

            inputs = inputs.to(device, non_blocking=True)
            cls_labels = cls_labels.to(device, non_blocking=True)

            # segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs,cls_labels)
            segs, fts_diver, attr_maps_raw, attn_weights, attn_pred  = model(inputs)
            # attr_maps_raw = cure_attr_map(model,inputs, ex_feats=fts_diver)
            cam_seco,_ = multi_scale_cam2(seco_net, inputs, (1.0, 0.5, 0.75, 1.5))
            cam_seco = F.interpolate(cam_seco,size = [20,20],mode='bilinear', align_corners=False)
            resized_segs = F.interpolate(segs, size=labels.shape[1:], mode='bilinear', align_corners=False)
                    
            one_batch_list = []
            for i, img_name in enumerate(name):
                cam_one_pic_list = []
                img_i = inputs[i]
                cls_label_i = cls_labels[i]
                flip_img = inputs.flip(-1)
                features = []
                combined_input = torch.cat([inputs, flip_img], dim=0)
                label_list = torch.nonzero(cls_label_i, as_tuple=False).squeeze(-1).tolist()

                # for sca in [1]:
                #     scaled_input = F.interpolate(combined_input, scale_factor=sca, mode='bilinear', align_corners=False)
                #     # print(scaled_input.shape)
                #     feature = resnet(scaled_input,cls_label_i)
                #     features.append((feature[0] + feature[1].flip(-1)))
                # for idx, label in enumerate(label_list):
                #     lpcam = get_lpcam_voc(img_i,label,features,cluster_centers,cluster_context).detach()
                #     cam_one_pic_list.append(lpcam)
                # cam_one_pic = torch.stack(cam_one_pic_list,dim=1).squeeze(0)
                # one_batch_list.append(cam_one_pic)
            for i, attr_map in enumerate(attr_maps_raw):
                cls_label = cls_labels[i]
                attn_weight = attn_weights[:,i,...]
                seg_attn = attn_pred[i,...].unsqueeze(0)

                refined_attr_maps, refined_pt_maps,cls_lst  = refine_cams_with_aff_seco(attr_map,cam_seco[i], attn_weight, cls_label, size=inputs.shape[2:], seg_attn=seg_attn, caa_thre=0.79,args=args,name=name)
                attr_aff_labels, _,pt_cam_labels,_ = refine_cams_with_bkg_weclip_pt(refined_attr_maps,refined_pt_maps,inputs[i], cls_lst, par,  labels.shape[-2:])
                # if args is not None:
                    # print(attr_aff_labels.shape,pt_cam_labels.shape)
                    # torch.save(attr_aff_labels.squeeze(0).cpu(),os.path.join(args.excel_mask_out_dir,name[0]+'.pt'))
                    # torch.save(pt_cam_labels.squeeze(0).cpu(),os.path.join(args.pt_mask_out_dir,name[0]+'.pt'))
                    # attr_aff_img = Image.fromarray(attr_aff_labels.squeeze(0).cpu().numpy().astype(np.uint8))
                    # attr_aff_img.save(os.path.join(args.excel_mask_out_dir, 'COCO_train2014_'+name[0] + '.png'))

                    # pt_cam_img = Image.fromarray(pt_cam_labels.squeeze(0).cpu().numpy().astype(np.uint8))
                    # pt_cam_img.save(os.path.join(args.pt_mask_out_dir, name[0] + '.png'))
            sms_attr_aff += list(attr_aff_labels.cpu().numpy().astype(np.int16))        
            pt_sms_attr_aff += list(pt_cam_labels.cpu().numpy().astype(np.int16))  
            preds += list(torch.argmax(resized_segs, dim=1).cpu().numpy().astype(np.int16))
            gts += list(labels.cpu().numpy().astype(np.int16))
            # count = count + 1
            # if count>=50:
            #     break
    attr_aff_score = evaluate.scores(gts, sms_attr_aff, num_classes=num_classes)
    pt_attr_aff_score = evaluate.scores(gts, pt_sms_attr_aff, num_classes=num_classes)
    seg_score = evaluate.scores(gts, preds, num_classes=num_classes)

    model.train()

    class_lst = voc.class_list if num_classes==21 else coco.class_list
    tab_results = format_tabs([attr_aff_score,seg_score,pt_attr_aff_score], name_list=["Attr_aff_Pseudo","Seg_Preds","PT Attr_aff_Pseudo"], cat_list=class_lst)

    return tab_results