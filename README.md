# GUTooth: 3D Teeth Segmentation via Geometric Unwrapping

[![arXiv](https://img.shields.io/badge/arXiv-2612.18635-b31b1b.svg)](https://arxiv.org/abs/2612.18635)

GUTooth combines single-image prediction with original-surface supervision for 3D tooth segmentation and identification. **Boundary-Relaxed Geometric Encoding (BRGE)** constructs a low-distortion normal map of the full dental arch together with explicit original-surface correspondences. Built on SAM2, the network automatically predicts tooth masks and identities from the normal map, while cross-domain supervision performs instance matching and mask supervision at sampled original vertices to reduce the influence of local compression during training. At inference, mask logits and tooth identities are mapped back to the original mesh vertices. GUTooth outperforms evaluated baselines on Teeth3DS and transfers directly to 3D-IOSSeg without target-dataset training.

![Method overview](assets/method_overview.png)

## Installation

Requirements: Linux, Python 3.12, an NVIDIA GPU, and a C++17 compiler with OpenMP.

### Conda

```bash
conda create -n gutooth --override-channels -c conda-forge python=3.12 pip -y
conda activate gutooth
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install setuptools wheel
SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -e .
python -m gutooth.build_native
```

### uv

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
uv pip install setuptools wheel
SAM2_BUILD_CUDA=0 uv pip install --no-build-isolation -e .
python -m gutooth.build_native
```

## Inference

Place the released `gutooth.pt` (trainable parameters, 18.23 MB) and the official SAM2.1 Hiera-B+ checkpoint in the repository root:

```bash
curl -fL https://huggingface.co/facebook/sam2.1-hiera-base-plus/resolve/main/sam2.1_hiera_base_plus.pt \
  -o sam2.1_hiera_base_plus.pt
python inference.py --input /path/to/scan.obj \
  --checkpoint gutooth.pt --sam-checkpoint sam2.1_hiera_base_plus.pt \
  --output results --device cuda:0
```

Outputs are saved to `results/<scan_name>.npz` containing `labels` and `instances` in the original vertex order (`0`: gingiva/background; `1..8` and `9..16`: the two hemiarches from central incisor to third molar).

![Segmentation results](assets/qualitative_comparison.png)

## Data Preparation

Download Teeth3DS from the [official repository](https://github.com/abenhamadou/3DTeethSeg_MICCAI_Challenges) and place the `.obj` meshes and matching `.json` annotations under one root directory. Using the patient-disjoint 1,200/600 split in `splits.json`, prepare the normal maps, surface correspondences, and vertex labels once:

```bash
python prepare_dataset.py --source /path/to/Teeth3DS --output data/cache
```

Progressive QEM simplification uses the compiled C++ backend by default (Python and `pyfqmr` backends are also available in `gutooth/qem.py`). Custom splits can be passed via `--split /path/to/split.json`.

## Training

Hyperparameters are configured in `config.yaml` (override with `--config`).

```bash
# Single GPU
python train.py --cache data/cache \
  --sam-checkpoint sam2.1_hiera_base_plus.pt --output runs/gutooth

# Two GPUs
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train.py \
  --cache data/cache --sam-checkpoint sam2.1_hiera_base_plus.pt \
  --output runs/gutooth
```

Training saves final trainable weights to `final.pt` and resumable checkpoints to `last.pt` (pass `--resume runs/gutooth/last.pt` to resume).

## Evaluation

### Teeth3DS

```bash
python inference.py --cache data/cache \
  --checkpoint gutooth.pt --sam-checkpoint sam2.1_hiera_base_plus.pt \
  --output results/test
python evaluate.py --cache data/cache --predictions results/test
```

Evaluation writes per-scan and dataset-average scores to `results/test/metrics.json` on the original mesh vertices, reporting OA, T-mIoU, Dice, and B-IoU.

### Transfer Evaluation on 3D-IOSSeg

Evaluate the Teeth3DS-trained `gutooth.pt` on all 179 scans of [3D-IOSSeg](https://github.com/MIVRC/Fast-TGCN) using the preconverted vertex labels (`3d_iosseg_labels.zip` provided in the release assets):

```bash
python -m zipfile -e 3d_iosseg_labels.zip data
python prepare_dataset.py --source /path/to/3D-IOSSeg \
  --labels data/iosseg/labels --split data/iosseg/split.json \
  --output data/iosseg_cache
python inference.py --cache data/iosseg_cache \
  --checkpoint gutooth.pt --sam-checkpoint sam2.1_hiera_base_plus.pt \
  --output results/iosseg
python evaluate.py --cache data/iosseg_cache --predictions results/iosseg --dataset 3d-iosseg
```

Transfer evaluation on 3D-IOSSeg reports OA, T-mIoU, Dice, and B-IoU on the original mesh vertices.
## Citation

If you find this work useful, please cite:

```bibtex
@article{xu2026gutooth,
  title={GUTooth: 3D Teeth Segmentation via Geometric Unwrapping},
  author={Xu, Wangyang and Qiao, Xin and Wan, Chenyou and Qi, Kun and Ge, Chenyang and Du, Shaoyi},
  journal={arXiv preprint arXiv:2612.18635},
  year={2026}
}
```