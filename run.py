import argparse
import importlib

from omegaconf import OmegaConf


STAGE_TO_MODULE = {
    "train_seg": "step.train_seg",
    "save_feature": "step.save_feature",
    "get_proto": "step.get_proto",
    "get_ptcam": "step.get_ptcam",
    "eval_cam_fig": "step.eval_cam_fig",
    "eval_new": "step.eval_new",
}

DEFAULT_PIPELINE = ["save_feature", "get_proto", "get_ptcam", "eval_new"]


def build_parser():
    parser = argparse.ArgumentParser(description="Unified entry for CDSP lightweight pipeline")
    parser.add_argument(
        "--config",
        default="configs/voc_attn_reg.yaml",
        type=str,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--stage",
        default="train_seg",
        type=str,
        choices=list(STAGE_TO_MODULE.keys()) + ["all"],
        help="Which stage to run. Use 'all' to run a full prototype pipeline.",
    )
    parser.add_argument(
        "--pipeline",
        default=",".join(DEFAULT_PIPELINE),
        type=str,
        help="Comma-separated stages used when --stage all",
    )

    # Keep legacy args for compatibility with existing stage scripts.
    parser.add_argument("--work_dir", default="results", type=str, help="Work directory")
    parser.add_argument("--resize_long", default=512, type=int, help="Resize long side")
    parser.add_argument("--eval_set", default="train", type=str, help="Dataset split for eval")
    parser.add_argument("--feature_list", default="train", type=str, help="Dataset split for feature extraction")
    parser.add_argument("--proto_save_dir", default="./proto", type=str, help="Prototype cache dir")
    parser.add_argument("--pt_mask_out_dir", default="results/pt_mask", type=str, help="PT-CAM output dir")
    parser.add_argument("--cam_eval_thres", default=0.30, type=float, help="Background threshold for CAM eval")
    parser.add_argument("--eps", default=0.4, type=float, help="Reserved compatibility arg")
    return parser


def run_single_stage(stage_name, args, cfg):
    module_name = STAGE_TO_MODULE[stage_name]
    module = importlib.import_module(module_name)
    if not hasattr(module, "main"):
        raise AttributeError(f"Module '{module_name}' has no main(args, cfg) function")
    print(f"[CDSP] Running stage: {stage_name} ({module_name})")
    module.main(args, cfg)


def run_pipeline(stages, args, cfg):
    for stage_name in stages:
        if stage_name not in STAGE_TO_MODULE:
            valid = ", ".join(STAGE_TO_MODULE.keys())
            raise ValueError(f"Unknown stage '{stage_name}'. Valid stages: {valid}")
        run_single_stage(stage_name, args, cfg)


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)

    if args.stage == "all":
        stages = [s.strip() for s in args.pipeline.split(",") if s.strip()]
        run_pipeline(stages, args, cfg)
    else:
        run_single_stage(args.stage, args, cfg)

    # dataset =  voc.VOC12SegDataset(
    #     root_dir=cfg.dataset.root_dir,
    #     name_list_dir=cfg.dataset.name_list_dir,
    #     split=args.eval_set,
    #     # stage='test',
    #     stage='val',
    #     aug=False,
    #     ignore_index=cfg.dataset.ignore_index,
    #     num_classes=cfg.dataset.num_classes,
    # )
    # print(len(dataset))
    # print(dataset[1])
 



# def save_feature(save_dir,ckpt_path,voc12_root):
#     model=resnet50_seg.Net_feature()
#     model.load_state_dict(torch.load(ckpt_path))
#     model.cuda()
#     model.eval()
 
#     dataset = voc12.dataloader.VOC12ClassificationDataset('voc12/train.txt',voc12_root=voc12_root)
#     data_loader = DataLoader(dataset,batch_size=1,shuffle=False,pin_memory=True,num_workers=12,drop_last=False)
#     print(len(data_loader))
#     tensor_logits = torch.zeros(len(data_loader),20)
#     tensor_label = torch.zeros(len(data_loader),20)
#     tensor_feature = {}
#     name2id = dict()
#     with torch.no_grad():
#         for i , pack in enumerate(tqdm(data_loader)):
#             img = pack['img'].cuda()
#             label = pack['label'].cuda()
#             # print(label.shape)
#             logits_32, feature =model(img, label)
#             name2id[pack['name'][0]] = i
#             # tensor_logits[]
#             tensor_feature [i] =feature[0].cpu()
#             tensor_label[i] = label[0]
 
#     os.makedirs(save_dir,exist_ok= True)
#     torch.save(tensor_feature,osp.join(save_dir,'tensor_feature.pt'))
#     torch.save(tensor_label,osp.join(save_dir,'tensor_label.pt'))
#     np.save(osp.join(save_dir,'name2id.npy'),name2id)
 
# def run(args):
#     save_feature(save_dir=os.path.join(args.feature_dir,'cam_feature'),ckpt_path=args.seg_weights_name + '.pth',voc12_root=args.voc12_root)