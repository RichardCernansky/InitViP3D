"""Benchmark params (M) and per-frame latency (ms) for the best-epoch
checkpoints of each LiViP3D/ViP3D training run.

Usage:
    PYTHONPATH=. python tools/benchmark_latency_params.py
    PYTHONPATH=. python tools/benchmark_latency_params.py --only "S1 (LiDAR only)" "S2 (+img-guided)"
    PYTHONPATH=. python tools/benchmark_latency_params.py --num-warmup 10 --num-timed 50
"""
import argparse
import gc
import importlib
import json
import os
import time

import torch
from mmcv import Config, DictAction
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint

from mmdet3d.datasets import build_dataloader, build_dataset
from mmdet3d.models import build_model

# A per-entry cfg_options dict overrides config entries for that model only,
# the same way --cfg-options does on the command line.
#
# deterministic=False is set in each model's own config, not here: with it,
# Voxelization lets threads race for voxel slots instead of assigning points
# in a fixed order. That is faster but makes inference non-reproducible, so
# every LiDAR row is measured the same way. The camera-only baseline has no
# voxel layer at all.

MODELS = [
    dict(
        name='Stage 1, multipoint offset1',
        config='work_dirs/perun/non-augmented/multipoint/s1_pp_offset1/livip3d_resnet50_offset1_nonorm.py',
        checkpoint='work_dirs/perun/non-augmented/multipoint/s1_pp_offset1/epoch_13.pth',
    ),
    dict(
        name='Stage 2, SMCA multipoint offset3',
        config='work_dirs/perun/non-augmented/multipoint/s2_smca_pp_offset3/livip3d_resnet50_smca_noguide_offset3_nonorm.py',
        checkpoint='work_dirs/perun/non-augmented/multipoint/s2_smca_pp_offset3/epoch_6.pth',
    ),
    dict(
        name='VoxelNeXt s1',
        config='work_dirs/perun/non-augmented/s1_lidar_only_voxelnext_b8/livip3d_resnet50_lidar_only_voxelnext.py',
        checkpoint='work_dirs/perun/non-augmented/s1_lidar_only_voxelnext_b8/epoch_8.pth',
    ),
    # Camera-only: no LiDAR branch, so no voxel layer to set.
    dict(
        name='ViP3D (baseline, camera-only)',
        config='work_dirs/beast/non-augmented/vip3d_6cam/vip3d_resnet50_6cam.py',
        checkpoint='work_dirs/beast/non-augmented/vip3d_6cam/epoch_16.pth',
    ),
    dict(
        name='Stage 1, LiDAR only, 5 sweeps',
        config='work_dirs/perun/non-augmented/s1_lidar_only_b8_nsweep5/livip3d_resnet50_lidar_only_nsweep5.py',
        checkpoint='work_dirs/perun/non-augmented/s1_lidar_only_b8_nsweep5/epoch_13.pth',
    ),
    dict(
        name='Stage 1, LiDAR only, 10 sweeps',
        config='work_dirs/perun/non-augmented/s1_lidar_only_b16/livip3d_resnet50_lidar_only.py',
        checkpoint='work_dirs/perun/non-augmented/s1_lidar_only_b16/epoch_13.pth',
    ),
    # dict(
    #     name='Stage 2, + SMCA camera',
    #     config='work_dirs/perun/non-augmented/s2_smca_noguide_b16/livip3d_resnet50_smca_noguide.py',
    #     checkpoint='work_dirs/perun/non-augmented/s2_smca_noguide_b16/epoch_4.pth',
    # ),
    # dict(
    #     name='Stage 1, LiDAR only, 10 sweeps, q100',
    #     config='work_dirs/perun/non-augmented/s1_lidar_only_b8_q100/livip3d_resnet50_lidar_only.py',
    #     checkpoint='work_dirs/perun/non-augmented/s1_lidar_only_b8_q100/epoch_13.pth',
    # ),
]


def import_plugin(cfg, config_path):
    if not cfg.get('plugin', False):
        return
    if hasattr(cfg, 'plugin_dir'):
        plugin_dir = cfg.plugin_dir
        _module_dir = os.path.dirname(plugin_dir)
    else:
        _module_dir = os.path.dirname(config_path)
    _module_dir = _module_dir.split('/')
    _module_path = _module_dir[0]
    for m in _module_dir[1:]:
        _module_path = _module_path + '.' + m
    importlib.import_module(_module_path)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


class UsedParamTracker:
    """Counts only the parameters that take part in a forward pass.

    A config builds modules the deployed model never calls: the LiDAR-only
    configs still declare img_backbone/img_neck, and heads or branches can be
    switched off by a flag. Those weights sit in state_dict and in
    count_params(), but cost nothing at inference, so a parameter total that
    includes them overstates the deployed model.

    Every module gets a forward hook; a module that fires has its *directly
    owned* parameters counted (recurse=False), so each parameter is attributed
    once, to the module whose forward actually consumed it. A parameter used
    functionally by its parent's forward -- not through a child module call --
    is still caught, because the parent is the module that owns it.

    The hooks must stay on for the whole warmup, not one frame: this is a
    sequential tracker, and the memory bank and query-interaction modules only
    fire once tracks exist, which is from the second frame onward. Counting off
    a single frame would miss them.
    """

    def __init__(self, model):
        self._fired = set()
        self._handles = [
            m.register_forward_hook(self._hook) for m in model.modules()]
        self._model = model

    def _hook(self, module, inputs, output):
        self._fired.add(id(module))

    def stop(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def count(self, trainable_only=False):
        """Used parameters; with trainable_only, those still requiring grad.

        The frozen ones are set by the config's fix_feats/fix_lidar, which flip
        requires_grad off in ViP3D.__init__. An optimizer lr_mult of 0.0 freezes
        a module just as effectively but leaves requires_grad True, so it is not
        reflected here -- those modules are listed in the config's paramwise_cfg.
        """
        return sum(
            p.numel()
            for m in self._model.modules() if id(m) in self._fired
            for p in m.parameters(recurse=False)
            if p.requires_grad or not trainable_only)


def benchmark_one(entry, num_warmup, num_timed, cudnn_benchmark=None,
                  cfg_options=None, fixed_input=False):
    cfg = Config.fromfile(entry['config'])
    import_plugin(cfg, entry['config'])
    # e.g. model.do_pred=False to time the detector/tracker without the
    # trajectory predictor, which runs largely on the host
    if cfg_options:
        cfg.merge_from_dict(cfg_options)

    # Input shapes are fixed here, so autotuning pays for itself after the
    # warmup. The CLI flag overrides the config so every model in a run gets
    # the same setting -- comparing models under different cuDNN behaviour
    # would measure the setting, not the architecture.
    if cudnn_benchmark is None:
        cudnn_benchmark = cfg.get('cudnn_benchmark', False)
    torch.backends.cudnn.benchmark = bool(cudnn_benchmark)

    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.test.test_mode = True
    # Disable in-forward debug prints and the BEV/SMCA visualisers: they add
    # tensor ops, host syncs and matplotlib/TensorBoard rendering that are not
    # part of real inference cost. model.debug is the single switch for both.
    cfg.model.debug = False

    dataset = build_dataset(cfg.data.test)
    data_loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=cfg.data.workers_per_gpu,
        dist=False,
        shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, entry['checkpoint'], map_location='cpu')
    n_params = count_params(model)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.eval()

    if fixed_input:
        # Replay one batch instead of walking the val set. Per-frame cost here
        # swings with how many agents and map polylines a frame holds, so a mean
        # over real traffic and a mean over one repeated frame are different
        # quantities -- a published figure with a near-zero std was measured
        # this way, and only this mode is comparable to it.
        one = next(iter(data_loader))
        data_loader = (one for _ in range(num_warmup + num_timed))

    total = num_warmup + num_timed
    pure_inf_time = 0.0
    timed_iters = 0
    # Per-frame times, not just the mean: on real nuScenes frames the predictor's
    # cost scales with the agent and polyline count, so the spread says whether a
    # reported mean came from varied frames or from one input replayed.
    per_frame = []
    # Hooks are live for the warmup only, so they add no overhead to any timed
    # frame. See UsedParamTracker for why one frame is not enough.
    used_tracker = UsedParamTracker(model)
    n_used = n_used_trainable = None
    for i, data in enumerate(data_loader):
        if i == num_warmup and used_tracker is not None:
            used_tracker.stop()
            n_used = used_tracker.count()
            n_used_trainable = used_tracker.count(trainable_only=True)
            used_tracker = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        if i >= num_warmup:
            pure_inf_time += elapsed
            per_frame.append(elapsed * 1000)
            timed_iters += 1
            if timed_iters % 50 == 0:
                print(f'  [{timed_iters}/{num_timed}] '
                      f'running avg {pure_inf_time / timed_iters * 1000:.1f} ms/frame')

        if i + 1 >= total:
            break

    if timed_iters == 0:
        raise RuntimeError(
            f'val set for {entry["name"]} yielded fewer than '
            f'{num_warmup + 1} frames; lower --num-warmup/--num-timed')

    latency_ms = pure_inf_time / timed_iters * 1000
    fps = 1000.0 / latency_ms

    del model, data_loader, dataset
    gc.collect()
    torch.cuda.empty_cache()

    srt = sorted(per_frame)
    mean = latency_ms
    var = sum((x - mean) ** 2 for x in per_frame) / len(per_frame)
    std = var ** 0.5
    return dict(
        params_m=n_params / 1e6,
        used_params_m=None if n_used is None else n_used / 1e6,
        used_trainable_params_m=(
            None if n_used_trainable is None else n_used_trainable / 1e6),
        trainable_params_m=n_trainable / 1e6,
        var_ms2=var,
        latency_ms=latency_ms,
        fps=fps,
        timed_iters=timed_iters,
        std_ms=std,
        min_ms=srt[0],
        p50_ms=srt[len(srt) // 2],
        p95_ms=srt[int(len(srt) * 0.95)],
        max_ms=srt[-1],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--num-warmup', type=int, default=30)
    ap.add_argument('--num-timed', type=int, default=200)
    ap.add_argument(
        '--only', nargs='*', default=None,
        help='subset of model names (as in MODELS[i]["name"]) to run')
    ap.add_argument(
        '--out', default='work_dirs/latency_params_results.json',
        help='where to dump raw results as JSON')
    ap.add_argument(
        '--checkpoint', default=None,
        help='benchmark this checkpoint instead of the MODELS list; the config '
             'defaults to the one mmdet dumped next to it in the work dir')
    ap.add_argument('--config', default=None, help='config for --checkpoint')
    ap.add_argument('--name', default=None, help='label for --checkpoint')
    ap.add_argument(
        '--cudnn-benchmark', dest='cudnn_benchmark', action='store_true',
        default=None,
        help='force torch.backends.cudnn.benchmark on for every model '
             '(default: whatever each config says, which is off)')
    ap.add_argument(
        '--no-cudnn-benchmark', dest='cudnn_benchmark', action='store_false',
        help='force it off for every model')
    ap.add_argument(
        '--cfg-options', nargs='+', action=DictAction, default=None,
        help='override config entries, e.g. model.do_pred=False')
    ap.add_argument(
        '--fixed-input', action='store_true',
        help='replay a single batch instead of walking the val set; matches a '
             'protocol whose reported std is near zero, and is NOT comparable '
             'to the default (which averages over real, varying frames)')
    args = ap.parse_args()

    if args.checkpoint:
        cfg = args.config
        if cfg is None:
            import glob as _glob
            cand = sorted(_glob.glob(os.path.join(
                os.path.dirname(args.checkpoint), '*.py')))
            if not cand:
                raise SystemExit('no config beside the checkpoint -- pass --config')
            cfg = cand[0]
        run_list = [dict(
            name=args.name or os.path.join(
                os.path.basename(os.path.dirname(args.checkpoint)),
                os.path.basename(args.checkpoint)),
            config=cfg, checkpoint=args.checkpoint)]
    else:
        run_list = MODELS

    results = []
    for entry in run_list:
        if args.only and entry['name'] not in args.only:
            continue
        print(f'\n=== Benchmarking {entry["name"]} ===')
        print(f'  config:     {entry["config"]}')
        print(f'  checkpoint: {entry["checkpoint"]}')
        # An entry's own cfg_options come first so a --cfg-options on the
        # command line still wins, as a CLI override should.
        opts = dict(entry.get('cfg_options') or {})
        opts.update(args.cfg_options or {})
        if opts:
            print(f'  cfg_options: {opts}')
        r = benchmark_one(entry, args.num_warmup, args.num_timed,
                          cudnn_benchmark=args.cudnn_benchmark,
                          cfg_options=opts or None,
                          fixed_input=args.fixed_input)
        r['cudnn_benchmark'] = torch.backends.cudnn.benchmark
        r['fixed_input'] = args.fixed_input
        r['name'] = entry['name']
        r['config'] = entry['config']
        r['checkpoint'] = entry['checkpoint']
        results.append(r)
        used = ('n/a' if r['used_params_m'] is None
                else f'{r["used_params_m"]:.2f}M'
                     f'/{r["used_trainable_params_m"]:.2f}M trainable')
        print(f'  -> params={r["params_m"]:.2f}M  used={used}  '
              f'latency={r["latency_ms"]:.1f}ms  fps={r["fps"]:.2f}  '
              f'(over {r["timed_iters"]} timed frames)')
        print(f'     mean {r["latency_ms"]:.2f} +- {r["std_ms"]:.2f}  '
              f'var {r["var_ms2"]:.3f}   '
              f'min {r["min_ms"]:.2f}  p50 {r["p50_ms"]:.2f}  '
              f'p95 {r["p95_ms"]:.2f}  max {r["max_ms"]:.2f} ms')

    outdir = os.path.dirname(args.out)
    if outdir:
        os.makedirs(outdir, exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f'\nRaw results written to {args.out}')

    print('\n| Experiment | Params (M) | Latency (ms) | FPS |')
    print('|---|---|---|---|')
    for r in results:
        print(f'| {r["name"]} | {r["params_m"]:.2f} | '
              f'{r["latency_ms"]:.1f} | {r["fps"]:.2f} |')


if __name__ == '__main__':
    main()
