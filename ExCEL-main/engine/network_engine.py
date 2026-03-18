from model.model_excel import ExCEL_model
from model.model_excel_pt import ExCEL_model_pt
from model.model_seco.model_seco import network
from model.model_excel_pseudo import ExCEL_model_pseudo
import torch
from collections import OrderedDict
def build_network(args):

    model = ExCEL_model(
                        clip_model=args.model, embedding_dim=args.embedding_dim, in_channels=args.in_channels, \
                        dataset_name=args.dataset_name, \
                        num_classes=args.num_classes, num_atrr_clusters=args.num_attri, json_file=args.attr_json,\
                        img_size=args.crop_size, mode=args.train_set, device='cuda')
    param_groups = model.get_param_groups()

    return model, param_groups

def build_network_pt(args):

    model = ExCEL_model_pt(
                        clip_model=args.model, embedding_dim=args.embedding_dim, in_channels=args.in_channels, \
                        dataset_name=args.dataset_name, \
                        num_classes=args.num_classes, num_atrr_clusters=args.num_attri, json_file=args.attr_json,\
                        img_size=args.crop_size, mode=args.train_set, device='cuda')
    param_groups = model.get_param_groups()

    return model, param_groups

from model.model_seco.model_seco import network

def build_network_seco(args):

    model = network(args,
    backbone=args.seco_backbone,
    num_classes=args.num_classes,
    pretrained=args.seco_pretrained,
    init_momentum=args.seco_momentum,
    aux_layer=args.seco_aux_layer
    )
    param_groups = model.get_param_groups()

    return model, param_groups

def build_network_pseudo(args):

    model = ExCEL_model_pseudo(
                        clip_model=args.model, embedding_dim=args.embedding_dim, in_channels=args.in_channels, \
                        dataset_name=args.dataset_name, \
                        num_classes=args.num_classes, num_atrr_clusters=args.num_attri, json_file=args.attr_json,\
                        img_size=args.crop_size, mode=args.train_set, device='cuda')
    param_groups = model.get_param_groups()

    return model, param_groups

def load_checkpoint_flex(model, ckpt_path, add_prefix=None, strip_prefix="module.", verbose=True):
    """
    model:       已构建好的 nn.Module（注意构图时的参数必须与训练时一致，如 ViT 的 patch_size、embed_dim、num_layers 等）
    ckpt_path:   权重路径（.pth / .pt）
    add_prefix:  若当前模型的 state_dict 键名都以某个前缀开头（例如 "module."），而 ckpt 没有，则可指定 add_prefix="module."
    strip_prefix:默认会剥离 "module." 前缀；若你的 ckpt 没有该前缀，可设为 None/""。
    """
    ckpt = torch.load(ckpt_path, map_location="cpu")

    # 常见几种保存方式的兼容：直接是 state_dict，或存放在 'state_dict'/'model'/'net' 键下
    if isinstance(ckpt, dict):
        if "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif "model" in ckpt:
            state = ckpt["model"]
        elif "net" in ckpt:
            state = ckpt["net"]
        else:
            # 可能就是个纯 state_dict
            state = ckpt
    else:
        state = ckpt

    new_state = OrderedDict()

    for k, v in state.items():
        nk = k
        # 1) 需要的话先去掉多余前缀（比如 'module.'）
        if strip_prefix:
            if nk.startswith(strip_prefix):
                nk = nk[len(strip_prefix):]
        # 2) 需要的话再加回前缀（针对当前模型是 DDP 包裹的情况）
        if add_prefix:
            nk = add_prefix + nk
        new_state[nk] = v

    model_keys = set(model.state_dict().keys())
    loadable_state = {k: v for k, v in new_state.items() if k in model_keys and v.size() == model.state_dict()[k].size()}

    # 打印诊断信息
    if verbose:
        missing = sorted(list(model_keys - set(loadable_state.keys())))
        unexpected = sorted([k for k in new_state.keys() if k not in model_keys])
        shape_mismatch = []
        for k, v in new_state.items():
            if k in model_keys and v.size() != model.state_dict()[k].size():
                shape_mismatch.append((k, tuple(v.size()), tuple(model.state_dict()[k].size())))
        print(f"[load] total in ckpt: {len(new_state)}")
        print(f"[load] loadable matched: {len(loadable_state)}")
        if unexpected:
            print(f"[load] unexpected keys (in ckpt, not in model): {len(unexpected)} e.g. {unexpected[:5]}")
        if missing:
            print(f"[load] missing keys (in model, not in ckpt): {len(missing)} e.g. {missing[:5]}")
        if shape_mismatch:
            print(f"[load] shape mismatch: {len(shape_mismatch)} e.g. {shape_mismatch[:3]}")

    # 真正加载（strict=False，避免因为少量 head/队列等模块不同而报错）
    msg = model.load_state_dict(loadable_state, strict=False)
    if verbose:
        print(msg)
    return model