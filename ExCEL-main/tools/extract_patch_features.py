import argparse
import os
import sys
import random
import json
from collections import defaultdict

# ensure repo root is on sys.path so local packages `datasets`, `model` can be imported
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from datasets import voc
from model.model_excel_pseudo import ExCEL_model_pseudo


def reservoir_update(buf, n_seen, x, K):
    # buf: list, n_seen: int (before seeing this x)
    if len(buf) < K:
        buf.append(x)
    else:
        r = random.randint(0, n_seen)
        if r < K:
            buf[r] = x
    return


def extract(args):
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # dataset
    ds = voc.VOC12SegDataset(root_dir=args.data_folder,
                             name_list_dir=args.list_folder,
                             split='train',
                             stage='train',
                             aug=False,
                             ignore_index=args.ignore_index,
                             num_classes=args.num_classes)

    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=args.num_workers)

    # model
    model = ExCEL_model_pseudo(
        clip_model=args.model,
        embedding_dim=args.embedding_dim,
        in_channels=args.in_channels,
        dataset_name=args.dataset_name,
        num_classes=args.num_classes,
        num_atrr_clusters=args.num_attri,
        json_file=args.attr_json,
        img_size=args.resize_size,
        mode='train',
        device='cuda'
    )
    model.to(device)
    ckpt = torch.load(args.model_path, map_location='cpu')
    new_state = {}
    for k, v in ckpt.items():
        kk = k.replace('module.', '')
        new_state[kk] = v
    model.load_state_dict(new_state, strict=False)
    model.eval()

    # prepare per-class buffers (exclude background index 0)
    K = args.max_per_class
    num_classes = args.num_classes
    class_buffers_pre = {c: [] for c in range(1, num_classes)}
    class_buffers_post = {c: [] for c in range(1, num_classes)}
    class_seen = {c: 0 for c in range(1, num_classes)}

    total = 0
    for idx, data in enumerate(loader):
        name, img, label, cls_label = data
        # name: tuple of str, img: tensor (1,C,H,W), cls_label: tensor (num_classes,) or (1,num_classes)
        img = img.to(device).float()
        # ensure cls_label shape (1, num_classes)
        if isinstance(cls_label, (list, tuple)):
            cls_label = torch.stack(cls_label, dim=0)
        cls_label = cls_label.to(device).float()

        # resize to model expected size
        _inputs = F.interpolate(img, size=[args.resize_size, args.resize_size], mode='bilinear', align_corners=False)

        # forward: model returns seg, attn_fts (pre-mul), attr_maps_raw, attn_weights, attn_pred
        with torch.no_grad():
            out = model(_inputs, cls_label)

        if isinstance(out, tuple) and len(out) >= 2:
            pre_fts = out[1]  # attn_fts clone() from model -> pre-multiplied fts
        else:
            raise RuntimeError('Unexpected model output, cannot find pre-multiplied fts')

        # compute encode_fts by applying model.cls_fc
        cls_encode = model.cls_fc(cls_label).unsqueeze(-1).unsqueeze(-1)
        post_fts = cls_encode * pre_fts

        # move to cpu numpy
        pre_np = pre_fts.detach().cpu().numpy()  # shape (batch, C, fh, fw)
        post_np = post_fts.detach().cpu().numpy()
        cls_np = cls_label.detach().cpu().numpy()

        # batch_size should be 1
        b = pre_np.shape[0]
        for bi in range(b):
            img_name = name[bi]
            feats_pre = pre_np[bi]  # (C, fh, fw)
            feats_post = post_np[bi]
            C, fh, fw = feats_pre.shape
            patches_pre = feats_pre.reshape(C, -1).T  # (num_patches, C)
            patches_post = feats_post.reshape(C, -1).T

            present = np.where(cls_np[bi] > 0)[0]
            # exclude background index 0 if present
            present = [int(p) for p in present if int(p) != 0]

            for cls_id in present:
                # reservoir sampling per-class
                buf_pre = class_buffers_pre[cls_id]
                buf_post = class_buffers_post[cls_id]
                n_seen = class_seen[cls_id]

                for p_idx in range(patches_pre.shape[0]):
                    vec_pre = patches_pre[p_idx].astype(np.float32)
                    vec_post = patches_post[p_idx].astype(np.float32)
                    # update pre
                    if len(buf_pre) < K:
                        buf_pre.append(vec_pre)
                    else:
                        r = random.randint(0, n_seen)
                        if r < K:
                            buf_pre[r] = vec_pre
                    # update post
                    if len(buf_post) < K:
                        buf_post.append(vec_post)
                    else:
                        r2 = random.randint(0, n_seen)
                        if r2 < K:
                            buf_post[r2] = vec_post
                    n_seen += 1

                class_seen[cls_id] = n_seen

        total += b
        if (idx + 1) % 50 == 0:
            print(f"Processed {idx+1} images, total images: {total}")

    # after loop: aggregate per-class arrays
    out_dir = args.out_dir
    all_pre = []
    all_post = []
    labels = []

    for cls_id in range(1, num_classes):
        arr_pre = np.stack(class_buffers_pre[cls_id], axis=0) if len(class_buffers_pre[cls_id]) > 0 else np.zeros((0, args.embedding_dim), dtype=np.float32)
        arr_post = np.stack(class_buffers_post[cls_id], axis=0) if len(class_buffers_post[cls_id]) > 0 else np.zeros((0, args.embedding_dim), dtype=np.float32)
        np.save(os.path.join(out_dir, f'class_{cls_id}_pre.npy'), arr_pre)
        np.save(os.path.join(out_dir, f'class_{cls_id}_post.npy'), arr_post)
        all_pre.append(arr_pre)
        all_post.append(arr_post)
        labels.extend([cls_id] * arr_pre.shape[0])

    # merge for tsne
    all_pre_concat = np.vstack([a for a in all_pre if a.shape[0] > 0])
    all_post_concat = np.vstack([a for a in all_post if a.shape[0] > 0])
    labels = np.array(labels)

    print('Total points pre:', all_pre_concat.shape)
    print('Total points post:', all_post_concat.shape)

    # PCA -> TSNE
    pca = PCA(n_components=min(50, args.embedding_dim))
    pre_pca = pca.fit_transform(all_pre_concat)
    post_pca = pca.transform(all_post_concat)

    tsne = TSNE(n_components=2, perplexity=args.perplexity, n_jobs=args.n_jobs, random_state=args.seed)
    pre_tsne = tsne.fit_transform(pre_pca)
    post_tsne = tsne.fit_transform(post_pca)

    # plotting
    class_names = voc.class_list
    cmap = plt.get_cmap('tab20')

    def plot_and_save(coords, labels, fname, xlim=None, ylim=None):
        fig, ax = plt.subplots(figsize=(10, 10))
        for ci in range(1, num_classes):
            mask = labels == ci
            if mask.sum() == 0:
                continue
            pts = coords[mask]
            ax.scatter(pts[:, 0], pts[:, 1], s=1, color=cmap((ci - 1) % 20), label=class_names[ci])

        # square aspect and remove axes
        ax.set_aspect('equal', adjustable='box')
        # set unified limits if provided so both plots are visually comparable
        if xlim is not None:
            ax.set_xlim(xlim)
        if ylim is not None:
            ax.set_ylim(ylim)
        ax.axis('off')

        # legend inside lower-right with semi-transparent white background
        leg = ax.legend(markerscale=4, fontsize=8, loc='lower right', frameon=True)
        leg.get_frame().set_facecolor('white')
        leg.get_frame().set_alpha(0.7)
        # remove legend edge if desired
        leg.get_frame().set_linewidth(0.0)

        # add a thin black border around the whole axes (in axes fraction coords)
        border = Rectangle((0.0, 0.0), 1.0, 1.0, transform=ax.transAxes,
                   fill=False, edgecolor='black', linewidth=3.0, zorder=1000)
        ax.add_patch(border)

        # tighten layout with small margins but keep fixed figure size so both images match
        plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)

        # save both PNG and PDF with fixed dpi and figure size (no bbox_inches) so both files have identical pixel dimensions
        png_path = os.path.join(out_dir, fname + '.png')
        pdf_path = os.path.join(out_dir, fname + '.pdf')
        fig.savefig(png_path, dpi=200)
        fig.savefig(pdf_path)
        plt.close(fig)

    # compute unified axis limits so both plots use the same coordinate scale
    all_x = np.concatenate([pre_tsne[:, 0], post_tsne[:, 0]])
    all_y = np.concatenate([pre_tsne[:, 1], post_tsne[:, 1]])
    x_min, x_max = float(all_x.min()), float(all_x.max())
    y_min, y_max = float(all_y.min()), float(all_y.max())
    # add small padding
    x_pad = (x_max - x_min) * 0.03
    y_pad = (y_max - y_min) * 0.03
    xlim = (x_min - x_pad, x_max + x_pad)
    ylim = (y_min - y_pad, y_max + y_pad)

    plot_and_save(pre_tsne, labels, 'fts_tsne', xlim=xlim, ylim=ylim)
    plot_and_save(post_tsne, labels, 'encode_fts_tsne', xlim=xlim, ylim=ylim)

    # save coords
    np.savez(os.path.join(out_dir, 'tsne_coords.npz'), pre=pre_tsne, post=post_tsne, labels=labels)

    # write report
    report = {
        'num_classes': num_classes - 1,
        'max_per_class': K,
        'per_class_counts': {str(c): len(class_buffers_pre[c]) for c in range(1, num_classes)}
    }
    with open(os.path.join(out_dir, 'report.json'), 'w') as f:
        json.dump(report, f, indent=2)

    print('Done. Outputs saved to', out_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, default='/home/labcv/dyj_WSSS/exp6.7/ExCEL-main/view_w/voc/2025-11/voc_train_voc_12-06-47-19/checkpoints/model_iter_30000.pth')
    parser.add_argument('--model', type=str, default='ExCEL_ViT-B/16')
    parser.add_argument('--attr_json', type=str, default='./attributes_text/descriptors_pascal_voc_gpt4.0_cluster_a_photo_of4.json')
    parser.add_argument('--embedding_dim', type=int, default=256)
    parser.add_argument('--in_channels', type=int, default=768)
    parser.add_argument('--num_attri', type=int, default=112)
    parser.add_argument('--dataset_name', type=str, default='pascal_voc')
    parser.add_argument('--resize_size', type=int, default=320)
    parser.add_argument('--data_folder', type=str, default='../VOC2012/')
    parser.add_argument('--list_folder', type=str, default='datasets/voc')
    parser.add_argument('--out_dir', type=str, default='w_outputs/tsne_feats')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--max_per_class', type=int, default=10000)
    parser.add_argument('--perplexity', type=int, default=30)
    parser.add_argument('--n_jobs', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--ignore_index', type=int, default=255)
    parser.add_argument('--num_classes', type=int, default=21)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    extract(args)
