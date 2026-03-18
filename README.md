# CDSP: CLIP + Dataset-Specific Prototypes for WSSS

Official codebase (research prototype) for CDSP, a weakly supervised semantic segmentation framework that enhances CLIP-based localization with dataset-specific prototype priors.

## Abstract

Weakly supervised semantic segmentation (WSSS) has recently benefited from CLIP-based localization, where frozen vision-language priors provide effective training-free seed cues from image-level labels.
However, existing CLIP-based methods mainly rely on generic vision-language semantics and do not explicitly model target-dataset feature structure, which can lead to incomplete object coverage and context-biased activations during pseudo-mask generation.
To address this issue, we propose CDSP, a hybrid CLIP-based WSSS framework that incorporates dataset-specific prototype priors into pseudo-mask generation.

CDSP introduces an auxiliary prototype branch that learns target-domain pixel representations under CLIP-derived supervision and constructs class-wise foreground and background prototype banks.
These prototypes produce prototype-guided activation maps (PT-CAM), providing dataset-specific complementary evidence to the original CLIP-CAMs.
An entropy-guided deterministic fusion strategy is further introduced to perform pixel-wise branch selection based on prediction confidence, yielding higher-quality pseudo masks.
CDSP is compatible with both conventional multi-stage pipelines and representative end-to-end CLIP-based WSSS frameworks.

Experiments on PASCAL VOC 2012 and MS COCO 2014 show that CDSP consistently improves pseudo-mask quality and final segmentation performance across different settings, achieving competitive or state-of-the-art results with favorable accuracy-efficiency trade-offs.

## Highlights

- Prototype branch for dataset-specific foreground/background priors
- PT-CAM generation with class-wise prototype banks
- Entropy-guided deterministic fusion with CLIP-CAM
- Unified lightweight entry script for multi-stage prototype pipeline

## Repository Layout

```text
ClipDSP/
├── run.py                       # Unified lightweight entry for stage-wise pipeline
├── dist_clip_voc_lp.py          # Main training script (VOC, LP branch)
├── configs/                     # YAML experiment configs
├── step/                        # Modular stage scripts for prototype pipeline
│   ├── save_feature.py
│   ├── get_proto.py
│   ├── get_ptcam.py
│   ├── eval_new.py
│   └── train_seg.py
├── datasets/                    # Dataset loaders and transforms
├── WeCLIP_model/                # Model definitions
├── utils/                       # Losses, metrics, optimizers, CRF helpers
├── clip/                        # CLIP-related modules
└── pytorch_grad_cam/            # CAM utilities
```

## Environment

Recommended:

- Python 3.8+
- PyTorch (CUDA-enabled)

Current repository does not include a top-level dependency lock file. You can start from:

```bash
conda create -n cdsp python=3.8 -y
conda activate cdsp
pip install -r clip/CLIPbase/requirements.txt
pip install omegaconf tqdm imageio kmeans-pytorch chainercv joblib tensorboard
```

If your environment already has these packages, skip duplicate installs.

## Dataset Preparation

### PASCAL VOC 2012

1. Download VOC 2012:

```bash
wget http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar
tar -xvf VOCtrainval_11-May-2012.tar
```

2. Download SBD-based augmented masks (SegmentationClassAug), then place them under VOC2012.

Expected layout:

```text
VOCdevkit/
└── VOC2012/
        ├── JPEGImages/
        ├── Annotations/
        ├── ImageSets/
        ├── SegmentationClass/
        └── SegmentationClassAug/
```

### MS COCO 2014

Download images and prepare VOC-style mask folders if you use COCO experiments.

## Pretrained Weights

Download CLIP ViT-B/16 weights:

https://openaipublic.azureedge.net/clip/models/5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f/ViT-B-16.pt

Put the file under a local pretrained folder and update config paths.

## Configuration

Edit YAML configs in configs/ before training.

Minimum fields to verify:

- dataset.root_dir
- dataset.name_list_dir
- clip_init.clip_pretrain_path

For VOC, use configs/voc_attn_reg.yaml.

## Unified Entry (Lightweight Refactor)

run.py now provides a unified stage dispatcher.

Run one stage:

```bash
python run.py --config configs/voc_attn_reg.yaml --stage save_feature
python run.py --config configs/voc_attn_reg.yaml --stage get_proto
python run.py --config configs/voc_attn_reg.yaml --stage get_ptcam
python run.py --config configs/voc_attn_reg.yaml --stage eval_new
```

Run full prototype pipeline:

```bash
python run.py --config configs/voc_attn_reg.yaml --stage all
```

Custom stage order:

```bash
python run.py --config configs/voc_attn_reg.yaml --stage all \
    --pipeline save_feature,get_proto,get_ptcam,eval_new
```

Useful args:

- --proto_save_dir (default: ./proto)
- --pt_mask_out_dir (default: results/pt_mask)
- --feature_list (default: train)
- --cam_eval_thres (default: 0.30)

## Main Training (End-to-End Script)

For the core training pipeline, run:

```bash
python dist_clip_voc_lp.py --config ./configs/voc_attn_reg.yaml
```

This script expects prototype cache files under proto/cluster_result by default.

## Reproducibility Notes

- Several scripts currently use hard-coded default paths (for example local checkpoint names).
- For clean public releases, prefer passing paths via config/CLI only.
- Keep experimental scripts in dedicated folders and document expected inputs/outputs.

## Project Status

This repository is currently in a semi-finished state.

The core pipeline has been lightly refactored and organized with GitHub Copilot to improve readability and reproducibility for early access.

After the full cleanup is completed, we will release:

- Full cleaned codebase
- Complete training/inference scripts
- Official checkpoints

## Acknowledgements

This project builds upon prior excellent work, including:

- WeCLIP (CVPR 2024)
- AFA (CVPR 2022)
- CLIP-ES (CVPR 2023)

Please cite the corresponding original papers when using their components.

## Citation

If you use CDSP in your research, please cite your paper. You can replace the template below with your final publication metadata:

```bibtex
@article{cdsp2026,
    title   = {CDSP: CLIP with Dataset-Specific Prototypes for Weakly Supervised Semantic Segmentation},
    author  = {Your Name and Coauthors},
    journal = {arXiv preprint arXiv:xxxx.xxxxx},
    year    = {2026}
}
```

