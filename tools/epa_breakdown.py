"""EPA split by distance from the ego vehicle and by class; writes epa_breakdown.json
into each eval dir. Unlike prediction_eval.py, unmatched tracks are also counted in
frames without ground truth.

    python tools/epa_breakdown.py work_dirs/.../eval/epoch_14 --dist-bins 15 30
"""
import argparse
import json
import os.path as osp
import pickle
import sys
from glob import glob

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, osp.dirname(osp.abspath(__file__)))
import prediction_eval as pe  # noqa: E402

CLASSES = ['car', 'truck', 'bus', 'trailer', 'motorcycle', 'bicycle', 'pedestrian']


def band_label(lo, hi):
    if lo == 0:
        return f'<{hi:g}m'
    return f'>{lo:g}m' if hi == np.inf else f'{lo:g}-{hi:g}m'


def load_ego_xy(info_path):
    """sample token -> ego (x, y) in global coordinates, from the LIDAR_TOP ego pose."""
    with open(info_path, 'rb') as f:
        infos = pickle.load(f)['infos']
    return {i['token']: np.asarray(i['ego2global_translation'][:2], dtype=np.float64) for i in infos}


def frame_counts(gt_agents, pred_agents, skip_if_no_gt):
    """prediction_eval.PredictionEval.evaluate() for one frame -> (matched, hits, unmatched, gt_valid)."""
    if len(gt_agents) == 0:
        return (0, 0, 0, 0) if skip_if_no_gt else (0, 0, len(pred_agents), 0)

    matched_of_gt = np.full(len(gt_agents), -1, dtype=int)
    if len(pred_agents) > 0:
        gt_xy = np.array([a.translation for a in gt_agents])
        cost = np.zeros((len(pred_agents), len(gt_agents)))
        for i, p in enumerate(pred_agents):
            cost[i] = pe.get_distances(p.translation, gt_xy)
            cost[i][cost[i] > pe.cfg.matching_threshold] = 10000.0
        rows, cols = linear_sum_assignment(cost)
        for r, c in zip(rows, cols):
            if cost[r, c] <= pe.cfg.matching_threshold:
                matched_of_gt[c] = r

    matched = hits = gt_not_valid = 0
    for i, gt in enumerate(gt_agents):
        if matched_of_gt[i] >= 0:
            matched += 1
            _, min_ade, min_fde = pe.get_argmin_trajectory(
                gt.future_traj, gt.future_traj_is_valid, pred_agents[matched_of_gt[i]].pred_future_trajs)
            if min_ade is not None and min_ade > 100.0:  # same guard as prediction_eval.py
                min_fde = None
            if gt.future_traj_is_valid[-1]:
                miss = min_fde > pe.cfg.miss_rate_threshold if min_fde is not None else None
                if not miss:
                    hits += 1
        if not gt.future_traj_is_valid[-1]:
            gt_not_valid += 1
    return matched, hits, len(pred_agents) - matched, len(gt_agents) - gt_not_valid


def epa(c):
    """EPA as prediction_eval.py defines it (clamped at 0); None without ground truth."""
    if c['gt'] == 0:
        return None
    return max((c['hits'] - pe.cfg.false_positive_penalty_coefficient * c['unmatched']) / c['gt'], 0.0)


def breakdown(eval_dir, infos, ego_xy, bands):
    with open(osp.join(eval_dir, 'results_nusc.json')) as f:
        data = json.load(f)
    results = data.get('results', data)
    preds = {tok: [pe.PredAgent.deserialize(b) for b in boxes] for tok, boxes in results.items()}

    rows = ['all'] + CLASSES
    cols = [('all', 0.0, np.inf)] + [(band_label(lo, hi), lo, hi) for lo, hi in bands]
    zero = lambda: dict(matched=0, hits=0, unmatched=0, gt=0)
    counts = {r: {c[0]: zero() for c in cols} for r in rows}
    check = zero()  # all/all with prediction_eval.py's frame skipping

    for index, info in enumerate(infos):
        tok = info['sample_token']
        if tok not in preds:
            break  # prediction_eval.py stops at the first frame without results
        ego = ego_xy[tok]
        frame_preds = preds[tok]
        gt_by_class = {k: pe.get_gt_agents(infos, index, {k}) for k in range(len(CLASSES))}
        gt_all = [a for k in range(len(CLASSES)) for a in gt_by_class[k]]

        for r in rows:
            if r == 'all':
                gts, prs = gt_all, frame_preds
            else:
                gts = gt_by_class[CLASSES.index(r)]
                prs = [p for p in frame_preds if p.tracking_name == r]
            g_d = np.array([np.hypot(*(a.translation - ego)) for a in gts])
            p_d = np.array([np.hypot(*(p.translation - ego)) for p in prs])
            for name, lo, hi in cols:
                g = [a for a, d in zip(gts, g_d) if lo <= d < hi]
                p = [q for q, d in zip(prs, p_d) if lo <= d < hi]
                m, h, u, n = frame_counts(g, p, skip_if_no_gt=False)
                c = counts[r][name]
                c['matched'] += m; c['hits'] += h; c['unmatched'] += u; c['gt'] += n
                if r == 'all' and name == 'all':
                    m, h, u, n = frame_counts(g, p, skip_if_no_gt=True)
                    check['matched'] += m; check['hits'] += h; check['unmatched'] += u; check['gt'] += n

    out = dict(bands=[c[0] for c in cols],
               epa={r: {c: epa(counts[r][c]) for c in counts[r]} for r in rows},
               counts=counts,
               check=dict(epa_with_frame_skipping=epa(check), counts=check))
    ref = osp.join(eval_dir, 'prediction_metrics.json')
    if osp.isfile(ref):
        with open(ref) as f:
            out['check']['prediction_metrics_EPA'] = json.load(f).get('EPA')
    with open(osp.join(eval_dir, 'epa_breakdown.json'), 'w') as f:
        json.dump(out, f, indent=2)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('eval_dirs', nargs='+', help='eval dirs holding results_nusc.json (globs ok)')
    p.add_argument('--dist-bins', nargs='+', type=float, default=[15, 30],
                   help='band edges in metres, e.g. "15 30" -> <15m, 15-30m, >30m')
    p.add_argument('--prediction-infos', default='nuscenes_prediction_infos_val.json',
                   help='the GT file env/eval_epochs.sbatch passes to prediction_eval.py')
    p.add_argument('--tracking-infos', default='data/nuscenes/nuscenes_tracking_infos_val.pkl',
                   help='info file with the per-sample ego pose')
    args = p.parse_args()

    dirs = [d.rstrip('/') for pat in args.eval_dirs for d in sorted(glob(pat))]
    todo = [d for d in dirs if osp.isfile(osp.join(d, 'results_nusc.json'))]
    for d in dirs:
        if d not in todo:
            print(f'skipping {d}: no results_nusc.json')
    if not todo:
        raise SystemExit('nothing to do')

    with open(args.prediction_infos) as f:
        infos = list(json.load(f).values())
    ego_xy = load_ego_xy(args.tracking_infos)
    edges = sorted(args.dist_bins)
    bounds = [0.0] + edges + [np.inf]
    bands = list(zip(bounds[:-1], bounds[1:]))

    for d in todo:
        print(f'\n=== {d}', flush=True)
        out = breakdown(d, infos, ego_xy, bands)
        ck = out['check']
        print(f'    check: all/all EPA with prediction_eval.py frame skipping {ck["epa_with_frame_skipping"]:.4f}'
              f'  vs prediction_metrics.json {ck.get("prediction_metrics_EPA", float("nan")):.4f}')
        print(f'    {"class":<12}' + ''.join(f'{b:>10}' for b in out['bands']) + '    GT agents per band')
        for r, row in out['epa'].items():
            cells = ''.join(f'{v:>10.3f}' if v is not None else f'{"--":>10}' for v in row.values())
            ngt = ' / '.join(str(out['counts'][r][b]['gt']) for b in out['bands'])
            print(f'    {r:<12}{cells}    {ngt}')
        print(f'    -> {osp.join(d, "epa_breakdown.json")}')


if __name__ == '__main__':
    main()
