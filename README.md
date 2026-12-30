# Digital submission

Source code of the diploma thesis. The model extends
[ViP3D](https://github.com/Tsinghua-MARS-Lab/ViP3D) (Gu et al., CVPR 2023), an
end-to-end camera model for 3D detection, tracking and trajectory prediction on
nuScenes, with a LiDAR branch. Added to ViP3D:

- a LiDAR backbone (PointPillars or VoxelNeXt) that produces a BEV feature map;
- object queries initialised from the peaks of a LiDAR BEV heatmap instead of
  learned embeddings;
- LiDAR BEV cross-attention in the decoder: one bilinear sample at the reference
  point, or 1, 3 or 5 learned offset points;
- camera fusion in a second training stage: SMCA cross-attention and
  image-guided query initialisation, as in TransFusion;
- track de-duplication at inference (`model.dedup_radius`);
- tools for evaluation, error analysis, latency and visualisation.

## Repository layout

| Path | Contents |
|---|---|
| `plugin/vip3d/models/` | the model: `vip3d.py` (full pipeline, heatmap query initialisation, de-duplication), `attention_dert3d.py` (camera, LiDAR BEV and SMCA cross-attention), `heatmap_head.py`, `img_bev_proj.py` (image-guided initialisation), `voxelnext_backbone.py`, `bev_vis.py` (TensorBoard images) |
| `plugin/vip3d/configs/perun/non-augmented/` | configs of the experiments in the thesis; `multipoint/` holds the learned-offset variants |
| `plugin/vip3d/configs/beast/` | configs used on a second machine (ViP3D camera baselines, runs with GT-paste augmentation) |
| `tools/` | training, testing, evaluation and analysis scripts |
| `env/requirements/` | environment build script, pinned requirements, mmdet3d patches |
| `env/*.sbatch` | Slurm jobs for training, evaluation and the latency benchmark |
| `nuscenes_prediction_infos_val.zip` | ground-truth futures for the prediction metrics (from ViP3D) |

## Environment

Python 3.8, CUDA 11.8, PyTorch 2.1.2, mmcv-full 1.7.2, mmdet 2.28.2,
mmsegmentation 0.30.0, mmdet3d v0.17.1 (with two patches) and
nuscenes-devkit 1.1.11. Training used 8 NVIDIA H200 GPUs.

```bash
conda create -y -n vip --override-channels -c nvidia/label/cuda-11.8.0 -c conda-forge \
    python=3.8 pip cuda-toolkit
conda activate vip && export CUDA_HOME=$CONDA_PREFIX
pip install -r env/requirements/requirements-perun.txt
MMCV_WITH_OPS=1 FORCE_CUDA=1 pip install --no-build-isolation mmcv-full==1.7.2
pip install mmdet==2.28.2 mmsegmentation==0.30.0
# mmcv 1.7 with torch 2.1: Scatter has to pass a torch.device to _get_stream
sed -i "s/_get_stream(device) for device in target_gpus/_get_stream(torch.device('cuda', device)) for device in target_gpus/" \
    "$(python -c 'import mmcv.parallel._functions as m; print(m.__file__)')"
git clone --branch v0.17.1 https://github.com/open-mmlab/mmdetection3d.git
for p in mmdet3d_beast_local mmdet3d-v0.17.1-torch2; do
    git -C mmdetection3d apply "$PWD/env/requirements/$p.patch"
done
(cd mmdetection3d && FORCE_CUDA=1 pip install --no-build-isolation --no-deps -e .)
pip install --no-deps nuscenes-devkit==1.1.11 lyft_dataset_sdk==0.0.8
```

- On a machine without a GPU, set `TORCH_CUDA_ARCH_LIST` before building
  (e.g. `"8.9;9.0+PTX"`).
- `env/requirements/pip-freeze.txt` lists the exact versions of all packages.
- On Slurm, `env/requirements/build_env.sbatch` runs the same steps, and
  `source env/requirements/activate.sh` activates the environment.
- The `#SBATCH` lines in `env/` (partition, account) are set for the Perun
  cluster. Change them for any other cluster.

## Data

1. Download the full nuScenes v1.0-trainval dataset and the map expansion from
   <https://www.nuscenes.org/download>. The LiDAR models also read `sweeps/`.
   Then link the dataset into the repository:
   ```bash
   mkdir -p data && ln -s /path/to/nuscenes data/nuscenes
   ```
2. Create `data/nuscenes/nuscenes_tracking_infos_{train,val}.pkl`:
   ```bash
   PYTHONPATH=. python tools/data_converter/nusc_tracking.py
   ```
3. Unpack the ground-truth futures for the prediction metrics:
   `unzip nuscenes_prediction_infos_val.zip`.
4. Download the DETR3D ResNet-50 checkpoint provided by ViP3D
   ([Google Drive](https://drive.google.com/drive/folders/18q2sQ-J-AxqeCO8FaAWKQ9Fi13PPv_MR?usp=drive_link))
   to `ckpt_init/detr3d_resnet50.pth`. The first-stage configs load the image
   backbone from it.

Only the configs in `configs/beast/augmented/` need the GT-paste database,
which `tools/create_temporal_gt_database.py` builds.

## Training

Training follows the two stages of TransFusion. Each stage starts from the best
epoch of the stage before it, set with `load_from`. The `load_from` paths in the
later-stage configs point to our own runs, so override them with your own
checkpoints.

All configs are in `plugin/vip3d/configs/perun/non-augmented/`


## Evaluation

`env/eval_epochs.sbatch` evaluates several epochs of one run in parallel, one per
GPU. For each checkpoint it runs two scripts:

- `tools/test.py`: detection and tracking (AMOTA);
- `tools/prediction_eval.py`: minADE, minFDE, MR and EPA.

Results are written to `<work_dir>/eval/epoch_<N><TAG>/`

Each analysis tool documents its usage in its docstring:

| Script | Output |
|---|---|
| `tools/detection_eval.py` | nuScenes detection metrics (mAP, NDS, TP errors) from an existing `results_nusc.json` |
| `tools/epa_breakdown.py` | EPA by distance and class |
| `tools/fp_breakdown.py` | detection false positives by cause |
| `tools/epa_threshold_sweep.py` | EPA at several score thresholds |
| `tools/visualize_predictions.py` | BEV figures of predictions and ground truth |
| `tools/benchmark_latency_params.py` | parameter count and per-frame latency (`env/benchmark_latency.sbatch`) |
| `tools/profile_stages.py` | time per stage of the forward pass |
| `tools/plot_loss.py` | training loss curves |

To see what the model attends to during training, add
`EXTRA="model.debug=True"`. This writes the BEV heatmaps, attention maps and
sampling points to TensorBoard (`tensorboard --logdir runs`).

## License and credits

- The code is built on the official ViP3D implementation
  (<https://github.com/Tsinghua-MARS-Lab/ViP3D>), released under the MIT License,
  Copyright (c) 2024 Tsinghua MARS Lab; see `LICENSE`.
- `plugin/vip3d/models/voxelnext_backbone.py` is ported from VoxelNeXt
  (<https://github.com/JIA-Lab-research/VoxelNeXt>).


```bibtex
@inproceedings{vip3d,
  title={ViP3D: End-to-end visual trajectory prediction via 3d agent queries},
  author={Gu, Junru and Hu, Chenxu and Zhang, Tianyuan and Chen, Xuanyao and Wang, Yilun and Wang, Yue and Zhao, Hang},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={5496--5506},
  year={2023}
}
```
