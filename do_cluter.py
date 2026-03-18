import os
import torch
from clip.CLIPbase import clip  # 替换为你的 clip 加载模块
from kmeans_pytorch import kmeans
from tqdm import tqdm

# === 路径设置 ===
prompt_dir = "./filtered_promptclean"
clip_model_path = "/home/labcv/dyj_WSSS/exp6.7/WeCLIP/pretrained/ViT-B-16.pt"
output_cluster_dir = "./clean_prompt_clusters"
os.makedirs(output_cluster_dir, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

# VOC 类别列表
class_names = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor"
]

# === 加载 CLIP 模型 ===
print("Loading CLIP model...")
model, _ = clip.load(clip_model_path, device=device)
model.eval()

# === 逐类聚类处理 ===
for cls in tqdm(class_names):
    print(cls)
    prompt_path = os.path.join(prompt_dir, f"{cls}.txt")
    if not os.path.exists(prompt_path):
        print(f"Warning: missing {prompt_path}")
        continue

    with open(prompt_path, "r", encoding="utf-8") as f:
        prompts = [line.strip() for line in f.readlines() if line.strip()]
    if len(prompts) < 5:
        continue

    # === 提取特征 ===
    with torch.no_grad():
        text_tokens = clip.tokenize(prompts).to(device)
        features = model.encode_text(text_tokens)
        features = features / features.norm(dim=-1, keepdim=True)  # [N, 512]

    # === 聚类（K=5）===
    n_clusters = 3
    cluster_ids_x, cluster_centers = kmeans(
        X=features, num_clusters=n_clusters, distance='cosine', device=device,tol = 0.1
    )

    # === 输出：每个簇的代表句（离中心最近） ===
    representative_prompts = [''] * n_clusters
    representative_distances = [float('inf')] * n_clusters

    for i, (prompt, feature) in enumerate(zip(prompts, features)):
        cluster_id = cluster_ids_x[i].item()
        center = cluster_centers[cluster_id].cuda()
        dist = 1 - torch.nn.functional.cosine_similarity(feature.unsqueeze(0), center.unsqueeze(0)).item()
        if dist < representative_distances[cluster_id]:
            representative_distances[cluster_id] = dist
            representative_prompts[cluster_id] = prompt

    # === 保存聚类中心代表 prompt ===
    out_path = os.path.join(output_cluster_dir, f"{cls}.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        for i in range(n_clusters):
            f.write(f"{representative_prompts[i].replace('a clean origami ','')}\n")

    # === 可选：保存中心向量 ===
    # print(cluster_centers.cpu())
    torch.save(cluster_centers.cpu(), os.path.join(output_cluster_dir, f"{cls}_centers.pt"))

print("✅ Clustering complete. Results saved to:", output_cluster_dir)