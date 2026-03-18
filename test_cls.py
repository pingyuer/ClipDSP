import os
import torch
import numpy as np
from tqdm import tqdm
from datasets import voc
from WeCLIP_model.resnet.resnet50_cam import Net  # 替换为你的分类模型
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

CLASS_NAMES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

def evaluate_thresholds(model, val_loader, thresholds=np.arange(0.1, 1, 0.02)):
    model.eval()
    model.cuda()

    print("Caching logits...")
    all_logits = []
    all_labels = []

    with torch.no_grad():
        for _, data in tqdm(enumerate(val_loader), total=len(val_loader), desc="Forward once"):
            _, inputs, _, cls_labels = data
            inputs = inputs.cuda()
            cls_labels = cls_labels.cuda()

            logits = model(inputs, 'val')  # [B, 20]
            all_logits.append(logits.cpu())
            all_labels.append(cls_labels.cpu())

    all_logits = torch.cat(all_logits, dim=0)  # [N, 20]
    all_labels = torch.cat(all_labels, dim=0)  # [N, 20]

    print("Evaluating thresholds...")
    all_acc = []
    all_acc_exact = []

    for thresh in thresholds:
        preds = (all_logits > thresh).int()
        labels = all_labels.int()

        correct_exact = (preds == labels).all(dim=1).sum().item()
        correct_total = (preds == labels).sum().item()
        total = labels.numel()

        acc_exact = correct_exact / labels.size(0)
        acc_total = correct_total / total

        # === Per-class stats ===
        per_class_correct = ((preds & labels) == 1).sum(dim=0).float()
        per_class_total = (labels == 1).sum(dim=0).float()
        per_class_acc = (per_class_correct / (per_class_total + 1e-8)).numpy()
        per_class_fn = (labels == 1).sum(dim=0) - (preds & labels).sum(dim=0)  # FN = 1但没预测出1

        # === Misclassification Confusion Matrix ===
        conf_matrix = torch.zeros((20, 20), dtype=torch.int32)
        for i in range(labels.size(0)):
            true = labels[i]
            pred = preds[i]
            for t in (true == 1).nonzero(as_tuple=False):
                t = t.item()
                if pred[t] == 1:
                    continue  # 正确预测跳过
                for p in (pred == 1).nonzero(as_tuple=False):
                    p = p.item()
                    if true[p] == 0:  # 错误预测为其他类
                        conf_matrix[t, p] += 1

        all_acc.append(acc_total)
        all_acc_exact.append(acc_exact)

        print(f"\n=== Threshold: {thresh:.2f} ===")
        print(f"Exact Match Acc: {acc_exact:.4f}")
        print(f"Average Accuracy (All Labels): {acc_total:.4f}")

        print("\nPer-Class Accuracy:")
        for i, acc in enumerate(per_class_acc):
            print(f"  {CLASS_NAMES[i]:<15}: {acc:.4f}")

        print("\nPer-Class True Positive Counts:")
        for i, count in enumerate(per_class_correct.int().tolist()):
            print(f"  {CLASS_NAMES[i]:<15}: {count}")

        print("\nPer-Class False Negative (Missed) Counts:")
        for i, count in enumerate(per_class_fn.int().tolist()):
            print(f"  {CLASS_NAMES[i]:<15}: {count}")

        print("\nMost Frequent Misclassifications (Top-1):")
        for i in range(20):
            row = conf_matrix[i]
            row[i] = 0  # 排除自身
            if row.sum() == 0:
                continue
            top_j = torch.argmax(row).item()
            print(f"  {CLASS_NAMES[i]:<15} → {CLASS_NAMES[top_j]:<15} ({conf_matrix[i, top_j].item()} times)")

    return thresholds, all_acc, all_acc_exact


def main():
    import argparse
    from omegaconf import OmegaConf

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/voc_attn_reg.yaml")
    parser.add_argument("--model_path", type=str, default='/home/labcv/dyj_WSSS/exp6.7/WeCLIP/res50_cam.pth')
    parser.add_argument("--batch_size", type=int, default=1)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)

    val_dataset = voc.VOC12SegDataset(
        root_dir=cfg.dataset.root_dir,
        name_list_dir=cfg.dataset.name_list_dir,
        split=cfg.val.split,
        stage='train',
        aug=False,
        ignore_index=cfg.dataset.ignore_index,
        num_classes=cfg.dataset.num_classes,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True,
    )

    model = Net()
    state_dict = torch.load(args.model_path, map_location='cpu')
    model.load_state_dict(state_dict, strict=False)

    thresholds, acc_total, acc_exact = evaluate_thresholds(model, val_loader)

    # Plot results
    plt.figure()
    plt.plot(thresholds, acc_total, label='Average Accuracy (All Labels)', marker='o')
    plt.plot(thresholds, acc_exact, label='Exact Match Accuracy', marker='x')
    plt.xlabel('Threshold')
    plt.ylabel('Accuracy')
    plt.title('Multi-Label Classification Accuracy vs Threshold')
    plt.legend()
    plt.grid(True)
    plt.savefig("threshold_accuracy_curve.png")
    plt.show()


if __name__ == "__main__":
    main()