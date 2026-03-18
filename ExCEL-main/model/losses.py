import torch
import torch.nn as nn

def get_seg_loss(pred, label, ignore_index=255):
    ce = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')

    bg_label = label.clone()
    bg_label[label!=0] = ignore_index
    bg_sum = (bg_label != ignore_index).long().sum()
    # bg_loss = F.cross_entropy(pred, bg_label.type(torch.long), ignore_index=ignore_index)
    bg_loss = ce(pred,bg_label.type(torch.long)).sum()/(bg_sum + 1e-6)
    fg_label = label.clone()
    fg_label[label==0] = ignore_index
    fg_sum = (fg_label != ignore_index).long().sum()
    # fg_loss = F.cross_entropy(pred, fg_label.type(torch.long), ignore_index=ignore_index)
    fg_loss = ce(pred,fg_label.type(torch.long)).sum()/(fg_sum + 1e-6)

    return (bg_loss + fg_loss) * 0.5

def get_ent_seg_loss(pred, label, weight=None ,ignore_index=255):
    ce = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')
    # print(ce)
    bg_label = label.clone()
    bg_label[label!=0] = ignore_index
    bg_sum = (bg_label != ignore_index).long().sum()
    # bg_loss = F.cross_entropy(pred, bg_label.type(torch.long), ignore_index=ignore_index)
    # print( ce(pred,bg_label.type(torch.long)).max(), ce(pred,bg_label.type(torch.long)).min())
    bg_loss = (weight*ce(pred,bg_label.type(torch.long))).sum()/(bg_sum + 1e-6)
    fg_label = label.clone()
    fg_label[label==0] = ignore_index
    fg_sum = (fg_label != ignore_index).long().sum()
    # fg_loss = F.cross_entropy(pred, fg_label.type(torch.long), ignore_index=ignore_index)
    fg_loss = (weight*ce(pred,fg_label.type(torch.long))).sum()/(fg_sum + 1e-6)

    return (bg_loss + fg_loss) * 0.5
# def get_ent_seg_loss(pred, label, weight=None, ignore_index=255):
#     """
#     Compute weighted segmentation loss with per-pixel reliability weight.

#     Args:
#         pred: Tensor, shape (B, C, H, W)
#             Segmentation logits (not softmaxed).
#         label: Tensor, shape (B, H, W)
#             Ground-truth pseudo labels.
#         weight: Tensor or None, shape (B, 1, H, W)
#             Pixel-wise reliability weight (in [0,1]); if None, uniform weighting.
#         ignore_index: int
#             Label index to ignore (e.g., 255).

#     Returns:
#         loss: scalar tensor
#     """

#     ce = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')  # raw pixel-wise CE
#     B, C, H, W = pred.shape

#     # compute pixel-wise CE map
#     ce_map = ce(pred, label.long())  # (B, H, W)

#     # add channel dim for broadcasting
#     ce_map = ce_map.unsqueeze(1)  # (B, 1, H, W)

#     # if no weight given, use ones
#     if weight is None:
#         weight = torch.ones_like(ce_map)

#     # mask ignore pixels
#     valid_mask = (label != ignore_index).unsqueeze(1).float()  # (B,1,H,W)

#     # ====== 分离前景 / 背景 ======
#     bg_mask = (label == 0).unsqueeze(1).float()
#     fg_mask = (label != 0).unsqueeze(1).float() * valid_mask

#     # weighted CE for each part
#     bg_sum = (bg_mask * valid_mask).sum() + 1e-6
#     fg_sum = (fg_mask * valid_mask).sum() + 1e-6

#     bg_loss = (ce_map * weight * bg_mask * valid_mask).sum() / bg_sum
#     fg_loss = (ce_map * weight * fg_mask * valid_mask).sum() / fg_sum

#     return 0.5 * (bg_loss + fg_loss)

def get_aff_loss(inputs, targets):

    pos_label = (targets == 1).type(torch.int16)
    pos_count = pos_label.sum() + 1
    neg_label = (targets == 0).type(torch.int16)
    neg_count = neg_label.sum() + 1
    #inputs = torch.sigmoid(input=inputs)

    pos_loss = torch.sum(pos_label * (1 - inputs)) / pos_count
    neg_loss = torch.sum(neg_label * (inputs)) / neg_count

    return 0.5 * pos_loss + 0.5 * neg_loss, pos_count, neg_count