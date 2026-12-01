"""Run the nuScenes DETECTION benchmark on a tracking results file.

tools/test.py only runs the tracking benchmark (AMOTA/MOTA), which scores
frames as a sequence and charges ID switches and fragmentation. The detection
benchmark scores every frame independently -- no track identity, no history --
and gives what tracking eval does not:

  * mAP averaged over four centre-distance thresholds (0.5/1/2/4 m), not just 2 m
  * the TP error breakdown: mATE, mASE, mAOE, mAVE, mAAE
  * NDS
  * precision-recall curves, rendered by the devkit itself

The only difference between the two result formats is field names, so this
reuses any results_nusc.json already on disk -- no re-inference.

    python tools/detection_eval.py work_dirs/.../eval/epoch_4_max
    python tools/detection_eval.py work_dirs/.../eval/*/          # several at once

Everything lands in a det/ subdirectory of each input: the converted
results_det.json, the metrics, and the rendered curves. Prints a one-line
summary per run.

metrics_summary.json also gets a 'tp_fp_counts' entry: exact GT/TP/FP/FN
counts per class at --pr-dist, which the devkit computes but does not save.
"""
import argparse
import json
import os
import os.path as osp
from glob import glob

import numpy as np

# tracking field -> detection field
RENAME = {'tracking_name': 'detection_name', 'tracking_score': 'detection_score'}
# carried by the tracking format, meaningless to the detection benchmark
DROP = ('tracking_id', 'pred_outputs', 'pred_probs')


def to_detection_format(src, dst):
    """Rewrite a tracking submission as a detection submission."""
    with open(src) as f:
        data = json.load(f)
    results = data.get('results', data)

    n = 0
    for boxes in results.values():
        for b in boxes:
            for old, new in RENAME.items():
                if old in b:
                    b[new] = b.pop(old)
            for k in DROP:
                b.pop(k, None)
            n += 1

    meta = data.get('meta', {})
    # the detection benchmark wants all five modality flags present
    for k in ('use_camera', 'use_lidar', 'use_radar', 'use_map', 'use_external'):
        meta.setdefault(k, False)

    with open(dst, 'w') as f:
        json.dump({'meta': meta, 'results': results}, f)
    return len(results), n


def pr_at_endpoint(details, cls, dist):
    """-> (recall, precision, confidence) where the PR curve runs out of boxes.

    The devkit stores each curve on a fixed 101-point recall grid, so the entries
    past the highest recall the model reached are zero-filled. The last entry
    with a nonzero confidence is therefore the real end of the curve: precision
    beyond it is 0 because nothing was submitted there, not because what was
    submitted was wrong.

    The confidence at that point is the diagnostic. A curve that ran out of
    genuine candidates ends near 0; one that ends at the model's score threshold
    was cut off, and every recall bin above it counts as zero precision in the
    AP average -- so AP understates the detector by however much of the curve
    was never submitted.
    """
    key = next((k for k in details
                if k.rsplit(':', 1)[0] == cls
                and abs(float(k.rsplit(':', 1)[1]) - dist) < 1e-6), None)
    if key is None:
        return None
    v = details[key]
    nz = [i for i, c in enumerate(v['confidence']) if c > 0]
    if not nz:
        return 0.0, 0.0, 0.0
    i = nz[-1]
    return v['recall'][i], v['precision'][i], v['confidence'][i]


def count_matches(gt_boxes, pred_boxes, classes, dist_th):
    """-> {class: {gt, tp, fp, fn, recall, precision}} over every submitted box.

    The end of the PR curve as integer counts. The devkit's accumulate() makes
    the same TP/FP decisions but keeps only the curve interpolated onto a
    101-point recall grid, so recall/precision read off metrics_details.json are
    rounded to 1% and N_GT is lost. This mirrors accumulate() exactly:
    predictions in descending score order (same tie-break), each matched to the
    nearest still-unmatched GT box of its class in the same frame, a match being
    BEV centre distance < dist_th. Boxes are the devkit's, after its range and
    bike-rack filtering.
    """
    from nuscenes.eval.common.utils import center_distance

    counts = {}
    for cls in classes:
        n_gt = sum(1 for b in gt_boxes.all if b.detection_name == cls)
        preds = [b for b in pred_boxes.all if b.detection_name == cls]
        confs = [b.detection_score for b in preds]
        order = [i for (_, i) in sorted((v, i) for (i, v) in enumerate(confs))][::-1]

        taken = set()
        tp = 0
        for idx in order:
            p = preds[idx]
            best, best_gt = np.inf, None
            for g_idx, g in enumerate(gt_boxes[p.sample_token]):
                if g.detection_name == cls and (p.sample_token, g_idx) not in taken:
                    dist = center_distance(g, p)
                    if dist < best:
                        best, best_gt = dist, g_idx
            if best < dist_th:
                taken.add((p.sample_token, best_gt))
                tp += 1
        counts[cls] = dict(gt=n_gt, tp=tp, fp=len(preds) - tp, fn=n_gt - tp,
                           recall=tp / n_gt if n_gt else 0.0,
                           precision=tp / len(preds) if preds else 0.0)
    return counts


def band_label(lo, hi):
    if lo == 0:
        return f'<{hi:g}m'
    return f'>{lo:g}m' if hi == np.inf else f'{lo:g}-{hi:g}m'


def ap_by_distance(gt_boxes, pred_boxes, cfg, edges):
    """-> {band: {mAP, classes, per_class: {cls: AP}, n_gt: {cls: N}}}

    The TransFusion breakdown (their Table 8): GT and predicted boxes are both
    restricted to one band of BEV distance from the ego vehicle, then AP is the
    devkit's own -- accumulate() + calc_ap() averaged over the four centre-distance
    thresholds, nothing re-implemented. The boxes are the devkit's after its range
    filter, so the last band ends at each class's eval range (50 m for vehicles,
    40 m for pedestrians, motorcycles and bicycles).

    mAP averages the classes the model predicts at all, not all 10 nuScenes
    classes: a class it never outputs scores 0 in every band and only dilutes it.
    """
    from nuscenes.eval.common.data_classes import EvalBoxes
    from nuscenes.eval.detection.algo import accumulate, calc_ap

    def in_band(boxes, lo, hi):
        out = EvalBoxes()
        for tok in boxes.sample_tokens:
            out.add_boxes(tok, [b for b in boxes[tok] if lo <= b.ego_dist < hi])
        return out

    predicted = {b.detection_name for b in pred_boxes.all}
    classes = [c for c in cfg.class_names if c in predicted]
    bounds = [0.0] + list(edges) + [np.inf]

    out = {}
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        gt, pred = in_band(gt_boxes, lo, hi), in_band(pred_boxes, lo, hi)
        per_class, n_gt = {}, {}
        for cls in classes:
            n_gt[cls] = sum(1 for b in gt.all if b.detection_name == cls)
            per_class[cls] = float(np.mean([
                calc_ap(accumulate(gt, pred, cls, cfg.dist_fcn_callable, th),
                        cfg.min_recall, cfg.min_precision)
                for th in cfg.dist_ths]))
        out[band_label(lo, hi)] = dict(
            lo=lo, hi=None if hi == np.inf else hi, classes=classes,
            mAP=float(np.mean(list(per_class.values()))) if per_class else 0.0,
            per_class=per_class, n_gt=n_gt)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('eval_dirs', nargs='+',
                   help='directories holding a results_nusc.json')
    p.add_argument('--dataroot', default='data/nuscenes')
    p.add_argument('--version', default='v1.0-trainval')
    p.add_argument('--eval-set', default='val')
    p.add_argument('--no-curves', action='store_true',
                   help='skip rendering the PR / TP curves')
    p.add_argument('--classes', nargs='*', default=['car', 'pedestrian'],
                   help='classes to break out in the per-class table')
    p.add_argument('--pr-dist', type=float, default=2.0,
                   help='centre-distance threshold for the precision/recall table; '
                        '2 m is what ViP3D prediction eval matches at')
    p.add_argument('--eval-classes', nargs='*', default=None,
                   help='evaluate and average over only these classes, e.g. the 7 the model is '
                        'trained on; default: all 10 nuScenes detection classes')
    p.add_argument('--dist-bins', nargs='*', type=float, default=None,
                   help='band edges in metres for AP by BEV distance from ego, '
                        'e.g. "15 30" -> <15m, 15-30m, >30m (TransFusion Table 8)')
    args = p.parse_args()

    dirs = [d for pat in args.eval_dirs for d in sorted(glob(pat))]
    todo = [d for d in dirs if osp.isfile(osp.join(d, 'results_nusc.json'))]
    for d in dirs:
        if d not in todo:
            print(f'skipping {d}: no results_nusc.json')
    if not todo:
        raise SystemExit('nothing to evaluate')

    # importing nuScenes is slow, and loading the DB slower, so do it once
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    cfg = config_factory('detection_cvpr_2019')
    if args.eval_classes:
        unknown = set(args.eval_classes) - set(cfg.class_names)
        if unknown:
            raise SystemExit(f'unknown --eval-classes: {sorted(unknown)}')
        # DetectionConfig insists on all 10 classes in class_range (the range filter needs
        # them), so restrict the list the devkit evaluates and averages over instead: mAP,
        # NDS and the mean TP errors then cover only these classes. Per-class values are
        # unchanged -- each class is matched on its own.
        cfg.class_names = [c for c in cfg.class_names if c in args.eval_classes]
        import nuscenes.eval.detection.render as nusc_render
        nusc_render.DETECTION_NAMES = cfg.class_names  # summary_plot loops over the fixed 10

    summary = []
    for d in todo:
        src = osp.join(d, 'results_nusc.json')
        out = osp.join(d, 'det')
        os.makedirs(out, exist_ok=True)
        dst = osp.join(out, 'results_det.json')
        nframes, nboxes = to_detection_format(src, dst)
        print(f'\n=== {d}\n    {nboxes} boxes over {nframes} frames -> {dst}')

        ev = DetectionEval(nusc, config=cfg, result_path=dst,
                           eval_set=args.eval_set, output_dir=out, verbose=False)
        m = ev.main(render_curves=not args.no_curves)

        m['eval_classes'] = list(cfg.class_names)
        m['tp_fp_counts'] = dict(
            dist_th=args.pr_dist,
            per_class=count_matches(ev.gt_boxes, ev.pred_boxes,
                                    cfg.class_names, args.pr_dist))
        if args.dist_bins:
            m['ap_by_distance'] = ap_by_distance(ev.gt_boxes, ev.pred_boxes, cfg,
                                                 sorted(args.dist_bins))
        with open(osp.join(out, 'metrics_summary.json'), 'w') as f:
            json.dump(m, f, indent=2)
        summary.append((d, m))
        print(f'    mAP={m["mean_ap"]:.4f}  NDS={m["nd_score"]:.4f}  -> {out}')

    print('\n===== detection metrics =====')
    print(f'  {"run":<46}{"mAP":>8}{"NDS":>8}{"mATE":>8}{"mAOE":>8}')
    for d, m in summary:
        t = m['tp_errors']
        print(f'  {d[-44:]:<46}{m["mean_ap"]:>8.4f}{m["nd_score"]:>8.4f}'
              f'{t["trans_err"]:>8.3f}{t["orient_err"]:>8.3f}')

    # Without --eval-classes, overall mAP/NDS average over all 10 nuScenes classes,
    # including the ones this model never predicts (they score 0 and drag the mean
    # down). Break out the classes that actually carry the comparison.
    print(f'\n===== per class ({", ".join(args.classes)}) =====')
    print(f'  {"run":<40}{"class":<12}{"AP":>7}{"NDS*":>7}'
          f'{"ATE":>7}{"ASE":>7}{"AOE":>7}{"AVE":>7}{"AAE":>7}')
    for d, m in summary:
        for c in args.classes:
            if c not in m['mean_dist_aps']:
                print(f'  {d[-38:]:<40}{c:<12}  not in the result')
                continue
            ap = m['mean_dist_aps'][c]
            e = m['label_tp_errors'][c]
            errs = [e['trans_err'], e['scale_err'], e['orient_err'],
                    e['vel_err'], e['attr_err']]
            # NDS as nuScenes defines it, applied to one class: not an official
            # per-class metric, but the same formula on that class's numbers.
            nds = (5 * ap + sum(1 - min(1.0, x) for x in errs)) / 10
            print(f'  {d[-38:]:<40}{c:<12}{ap:>7.3f}{nds:>7.3f}'
                  + ''.join(f'{x:>7.3f}' for x in errs))
    print('  NDS* = (5*AP + sum(1 - min(1, err))) / 10 on this class alone;'
          ' NDS is officially defined over all 10 classes.')

    # Precision/recall at a single threshold, which is what "what does it get
    # wrong, in percent" actually asks for. AP hides this: it averages over
    # four thresholds and the whole recall range, so a class can have a low AP
    # either because its boxes are imprecise or because it never found many.
    # Matching here is centre distance in BEV, 1:1, no IoU -- the same criterion
    # ViP3D's prediction eval uses at its first step, so these are comparable.
    print(f'\n===== precision / recall @ {args.pr_dist} m centre distance =====')
    for d, m in summary:
        details_path = osp.join(d, 'det', 'metrics_details.json')
        details = {}
        if osp.isfile(details_path):
            with open(details_path) as f:
                details = json.load(f)
        rows = []
        for c, k in m['tp_fp_counts']['per_class'].items():
            pr = pr_at_endpoint(details, c, args.pr_dist)
            conf = pr[2] if pr is not None else float('nan')
            rows.append((c, k, conf, m['mean_dist_aps'][c]))
        rows.sort(key=lambda r: -r[1]['recall'])  # worst recall last: reads top-down
        print(f'\n  {d}')
        # recall/prec are at one threshold; AP is the devkit's per-class mean
        # over all four, so the two columns are not two views of one number
        print(f'    {"class":<22}{"GT":>7}{"TP":>7}{"FP":>7}{"FN":>7}'
              f'{"recall":>8}{"prec":>8}{"conf@end":>10}{"AP(4ths)":>10}')
        for c, k, conf, ap in rows:
            note = '   never predicted' if k['tp'] + k['fp'] == 0 else ''
            print(f'    {c:<22}{k["gt"]:>7d}{k["tp"]:>7d}{k["fp"]:>7d}{k["fn"]:>7d}'
                  f'{100 * k["recall"]:>7.1f}%{100 * k["precision"]:>7.1f}%'
                  f'{conf:>10.3f}{ap:>10.3f}{note}')
    print('\n  GT = boxes in range;  TP = matched;  FP = submitted but unmatched;'
          '  FN = GT never matched.')
    print('  Counts are over every submitted box, i.e. the end of the PR curve.')
    print('  recall = TP / GT;  prec = TP / (TP + FP).')
    if args.dist_bins:
        print('\n===== AP by BEV distance from ego =====')
        print('  "all" = no distance filter, averaged over the same classes as the bands.')
        for d, m in summary:
            bands = m['ap_by_distance']
            classes = next(iter(bands.values()))['classes']
            labels = list(bands)
            print(f'\n  {d}\n    mAP over: {", ".join(classes)}')
            print(f'    {"class":<14}{"all":>8}' + ''.join(f'{b:>10}' for b in labels)
                  + '   GT per band')
            mean_all = np.mean([m['mean_dist_aps'][c] for c in classes]) if classes else 0.0
            print(f'    {"mAP":<14}{mean_all:>8.3f}'
                  + ''.join(f'{bands[b]["mAP"]:>10.3f}' for b in labels))
            for c in classes:
                print(f'    {c:<14}{m["mean_dist_aps"][c]:>8.3f}'
                      + ''.join(f'{bands[b]["per_class"][c]:>10.3f}' for b in labels)
                      + '   ' + ' / '.join(str(bands[b]['n_gt'][c]) for b in labels))

    # print('  conf@end is the score of the lowest-confidence box submitted. When it')
    # print('  sits at the model\'s filter_score_thresh the curve was truncated, not')
    # print('  exhausted: the detector had more boxes and the gate dropped them, so')
    # print('  AP is lower than the detector itself.')


if __name__ == '__main__':
    main()
