import os
import json
import torch
from clip.CLIPbase import clip
from tqdm import tqdm
from multiprocessing import Pool, cpu_count, Manager

# 路径配置
clip_model_path = "pretrained/ViT-B-16.pt"
json_path = "./image_prompt_mapping_conditional.json"
output_weight_path = "./image_zeroshot_weights.pt"

device = "cuda" if torch.cuda.is_available() else "cpu"

# 全局模型（避免重复加载）
model, _ = clip.load(clip_model_path, device=device)
model.eval()

# 载入 prompt json
with open(json_path, "r", encoding="utf-8") as f:
    image_prompts_dict = json.load(f)

image_ids = list(image_prompts_dict.keys())


def process_image(image_id):
    prompts = image_prompts_dict[image_id]
    assert len(prompts) == 20, f"{image_id} 不满足 20 个 prompt"

    with torch.no_grad():
        tokens = clip.tokenize(prompts).to(device)
        text_feats = model.encode_text(tokens)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)
    return image_id, text_feats.cpu()


# 使用进程池并行
if __name__ == '__main__':
    torch.multiprocessing.set_start_method('spawn', force=True)  # 多进程兼容性
    print(f"Processing {len(image_ids)} images with multiprocessing...")

    results = {}
    with Pool(processes=min(cpu_count(), 3)) as pool:  # 限制最大进程数为 8
        for image_id, feats in tqdm(pool.imap_unordered(process_image, image_ids), total=len(image_ids)):
            results[image_id] = feats

    # 保存
    torch.save(results, output_weight_path)
    print(f"✅ All zero-shot weights saved to: {output_weight_path}")