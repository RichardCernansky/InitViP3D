"""
Bird's-eye-view figures of a results file against the ground truth, for the
qualitative evaluation. Only the 7 trained classes are drawn (car, truck, bus,
trailer, motorcycle, bicycle, pedestrian).

Encoding. Colour = class, for the ground truth and the predictions alike; the
style tells them apart:
    ground truth  translucent filled box; dashed line to where the object really
                  is over the next 6 s, ending in an x
    prediction    outlined box; solid predicted trajectory -- the most likely of
                  the 6 modes bold and ending in a dot, the other 5 faint
So an outline on a fill of the same colour is a correct detection, on a fill of
another colour a wrong class; a fill without an outline is a missed object, an
outline without a fill a false positive. Ground-truth objects without a single
LiDAR or radar point are left out, as in the nuScenes detection evaluation.
The view is centred on the ego vehicle
(dark grey), heading up; the dotted rings mark 15 m and 30 m, the distance bins
of the detection analysis, and the bar is 10 m. Underneath, the road layout from
the nuScenes map expansion (road and car parks, walkways, pedestrian crossings,
lane and road dividers in white); --no_map leaves it out.

Writes, for every selected frame (the same names for every model):
    <out>/scenes/<scene>-f<frame>_gt.png|pdf     ground truth only
    <out>/scenes/<scene>-f<frame>_full.png|pdf   ground truth and the model's tracks
    <out>/legend.png|pdf                  one legend for all images
    <out>/index.txt                       frame, scene, frame number, scene description, sample token

Run on a compute node from the repo root, e.g.
    python tools/visualize_predictions.py \\
        --results work_dirs/perun/non-augmented/pointpillars/s2_smca_noguide_b8/eval/epoch_5_max/results_nusc.json \\
        --stride 100 --num_samples 60
--scenes scene-0103 scene-0553 draws every keyframe of those scenes instead.
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.path import Path
from matplotlib.patches import Circle, Patch, PathPatch, Polygon
from pyquaternion import Quaternion
from shapely.geometry import box as shapely_box
from shapely.geometry.polygon import orient

# Colour per class, from the dataviz reference palette (light mode). The four
# vehicle classes and the three small classes are checked as separate groups
# (all pairs, colour-blind separation dE >= 13.1 and >= 12.6); between the groups
# the object size tells the classes apart.
CLASS_COLORS = {
    'car':        '#257de0',  # blue
    'truck':      '#008a17',  # green
    'bus':        '#f2a600',  # yellow
    'trailer':    '#ee7fac',  # magenta
    'pedestrian': '#6a4ce2',  # violet
    'motorcycle': '#f47230',  # orange
    'bicycle':    '#00b894',  # aqua
}
# nuScenes GT category -> one of the 7 classes, the mapping of the detection evaluation;
# every other category (barrier, traffic cone, construction vehicle, ...) is not drawn
GT_CLASS = {
    'vehicle.car':                          'car',
    'vehicle.truck':                        'truck',
    'vehicle.bus.bendy':                    'bus',
    'vehicle.bus.rigid':                    'bus',
    'vehicle.trailer':                      'trailer',
    'vehicle.motorcycle':                   'motorcycle',
    'vehicle.bicycle':                      'bicycle',
    'human.pedestrian.adult':               'pedestrian',
    'human.pedestrian.child':               'pedestrian',
    'human.pedestrian.construction_worker': 'pedestrian',
    'human.pedestrian.police_officer':      'pedestrian',
}

TEXT = '#191919'        # labels, scale bar
TEXT_2 = '#666666'      # ring labels, neutral legend keys
GRID = '#bbbbbb'        # rings, frame
EGO = '#4d4d4d'
EGO_LENGTH, EGO_WIDTH = 4.5, 2.0   # metres
NUM_FUTURE = 12         # GT future: 12 keyframes = 6 s, as the predictions
RINGS = (15, 30)        # metres
MIN_MOVE = 1.0          # metres; endpoint markers only on objects that move
GT_FILL_ALPHA = 0.45
# Road layout from the nuScenes map expansion, in neutral tones behind the objects:
# layer -> fill colour (later layers drawn on top), and the dividers as white lines
MAP_FILLS = {
    'drivable_area': '#e4e4e4',
    'carpark_area':  '#e4e4e4',
    'walkway':       '#f1ede4',
    'ped_crossing':  '#d0d0d0',
}
MAP_LINES = {
    'road_divider': '-',
    'lane_divider': (0, (4, 3)),
}


def yaw_of(q):
    """Quaternion [w, x, y, z] -> yaw about the vertical axis (rad)."""
    return Quaternion(q).yaw_pitch_roll[0]


class EgoView:
    """Global coordinates -> plot coordinates: ego at the origin, heading up (+y)."""

    def __init__(self, ego_translation, ego_yaw):
        self.t = np.asarray(ego_translation[:2], dtype=float)
        self.a = np.pi / 2 - ego_yaw
        c, s = np.cos(self.a), np.sin(self.a)
        self.R = np.array([[c, -s], [s, c]])

    def xy(self, pts):
        """(..., >=2) global points -> (..., 2) plot points."""
        return (np.asarray(pts, dtype=float)[..., :2] - self.t) @ self.R.T

    def yaw(self, yaw):
        return yaw + self.a


def box_corners(center, w, l, yaw):
    """Corners of a w x l box (length along the heading) and its front midpoint."""
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    local = np.array([[l / 2, w / 2], [-l / 2, w / 2], [-l / 2, -w / 2], [l / 2, -w / 2]])
    return local @ R.T + center, R @ np.array([l / 2, 0.0]) + center


def gt_objects(nusc, token):
    """GT objects of the 7 classes in a sample, each with its future track (global xy)."""
    objs = []
    for ann_token in nusc.get('sample', token)['anns']:
        ann = nusc.get('sample_annotation', ann_token)
        cls = GT_CLASS.get(ann['category_name'])
        if cls is None or ann['num_lidar_pts'] + ann['num_radar_pts'] == 0:
            continue   # not one of the 7 classes, or not a single sensor point (ignored by the evaluation)
        future, cur = [], ann
        for _ in range(NUM_FUTURE):
            if not cur['next']:
                break
            cur = nusc.get('sample_annotation', cur['next'])
            future.append(cur['translation'][:2])
        objs.append(dict(cls=cls, translation=ann['translation'], size=ann['size'],
                         rotation=ann['rotation'],
                         future=np.array(future, dtype=float).reshape(-1, 2)))
    return objs


def scene_info(nusc, token):
    """(scene name, keyframe index within the scene, scene description, map location)."""
    sample = nusc.get('sample', token)
    scene = nusc.get('scene', sample['scene_token'])
    frame, cur = 0, sample
    while cur['prev']:
        cur = nusc.get('sample', cur['prev'])
        frame += 1
    location = nusc.get('log', scene['log_token'])['location']
    return scene['name'], frame, scene['description'], location


def setup_axes(ax, R):
    ax.set_xlim(-R, R)
    ax.set_ylim(-R, R)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(GRID)
        spine.set_linewidth(0.6)
    for r in RINGS:
        if r < R:
            ax.add_patch(Circle((0, 0), r, fill=False, edgecolor=GRID, linewidth=0.5,
                                linestyle=(0, (1, 2)), zorder=0))
            d = r / np.sqrt(2) + 0.5
            ax.text(d, d, f'{r} m', fontsize=5, color=TEXT_2, ha='left', va='bottom',
                    zorder=0, clip_on=True)
    x0 = y0 = -0.92 * R
    ax.plot([x0, x0 + 10], [y0, y0], color=TEXT, linewidth=1.0, solid_capstyle='butt', zorder=7)
    ax.text(x0 + 5, y0 + 0.02 * R, '10 m', fontsize=5, color=TEXT, ha='center', va='bottom',
            zorder=7, clip_on=True)


def draw_ego(ax):
    corners, front = box_corners(np.zeros(2), EGO_WIDTH, EGO_LENGTH, np.pi / 2)
    ax.add_patch(Polygon(corners, closed=True, facecolor=EGO, edgecolor=EGO,
                         linewidth=0.5, zorder=6))
    ax.plot([0, front[0]], [0, front[1]], color='white', linewidth=0.8, zorder=6.5)


def _parts(geom, kind):
    """The non-empty parts of a shapely geometry that are of type kind ('Polygon', 'LineString')."""
    if geom.is_empty:
        return []
    if geom.geom_type == kind:
        return [geom]
    return [g for g in getattr(geom, 'geoms', []) if g.geom_type == kind and not g.is_empty]


def polygon_path(poly, view):
    """Shapely polygon in global coordinates -> matplotlib path in the ego view, holes kept empty."""
    poly = orient(poly, sign=1.0)               # exterior counter-clockwise, holes clockwise
    verts, codes = [], []
    for ring in [poly.exterior, *poly.interiors]:
        pts = view.xy(np.asarray(ring.coords))
        verts.extend(pts)
        codes.extend([Path.MOVETO] + [Path.LINETO] * (len(pts) - 2) + [Path.CLOSEPOLY])
    return Path(verts, codes)


def map_shapes(nusc_map, view, R):
    """Road layout around the ego from the nuScenes map expansion, in plot coordinates and cut
    to the visible window: ([(path, colour, zorder)], [(points, linestyle)])."""
    h = R * np.sqrt(2)                          # axis-aligned box around the rotated view
    x, y = view.t
    bounds = (x - h, y - h, x + h, y + h)
    window = shapely_box(*bounds)
    records = nusc_map.get_records_in_patch(bounds, list(MAP_FILLS) + list(MAP_LINES),
                                            mode='intersect')
    fills, lines = [], []
    for i, (layer, color) in enumerate(MAP_FILLS.items()):
        for token in records[layer]:
            rec = nusc_map.get(layer, token)
            for ptoken in rec.get('polygon_tokens', [rec.get('polygon_token')]):
                poly = nusc_map.extract_polygon(ptoken)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                for part in _parts(poly.intersection(window), 'Polygon'):
                    fills.append((polygon_path(part, view), color, -4 + 0.1 * i))
    for layer, style in MAP_LINES.items():
        for token in records[layer]:
            try:
                line = nusc_map.extract_line(nusc_map.get(layer, token)['line_token'])
            except ValueError:                  # a divider with fewer than 2 nodes
                continue
            for part in _parts(line.intersection(window), 'LineString'):
                lines.append((view.xy(np.asarray(part.coords)), style))
    return fills, lines


def draw_map(ax, shapes):
    fills, lines = shapes
    for path, color, z in fills:
        ax.add_patch(PathPatch(path, facecolor=color, edgecolor='none', zorder=z))
    for pts, style in lines:
        ax.plot(pts[:, 0], pts[:, 1], color='white', linewidth=0.6, linestyle=style, zorder=-1)


def draw_gt(ax, view, gt, R):
    """Filled boxes and dashed future tracks of the ground truth."""
    for obj in gt:
        center = view.xy(obj['translation'])
        if np.abs(center).max() > R:
            continue
        color = CLASS_COLORS[obj['cls']]
        w, l = obj['size'][0], obj['size'][1]
        corners, front = box_corners(center, w, l, view.yaw(yaw_of(obj['rotation'])))
        ax.add_patch(Polygon(corners, closed=True, facecolor=to_rgba(color, GT_FILL_ALPHA),
                             edgecolor='none', zorder=2))
        ax.plot([center[0], front[0]], [center[1], front[1]], color=color, linewidth=0.4, zorder=2)
        if len(obj['future']):
            track = np.vstack([center, view.xy(obj['future'])])
            ax.plot(track[:, 0], track[:, 1], color=color, linewidth=0.9,
                    linestyle=(0, (3, 2)), zorder=3)
            if np.linalg.norm(track[-1] - center) >= MIN_MOVE:
                ax.plot([track[-1, 0]], [track[-1, 1]], marker='x', markersize=3.5,
                        markeredgewidth=0.9, color=color, zorder=3)


def draw_preds(ax, view, boxes, R, score_thr, top_mode_only):
    """Outlined boxes and solid predicted trajectories of the model's tracks."""
    for box in boxes:
        cls = box.get('tracking_name')
        if cls not in CLASS_COLORS or box.get('tracking_score', 1.0) < score_thr:
            continue
        center = view.xy(box['translation'])
        if np.abs(center).max() > R:
            continue
        color = CLASS_COLORS[cls]
        w, l = box['size'][0], box['size'][1]
        corners, front = box_corners(center, w, l, view.yaw(yaw_of(box['rotation'])))
        # white halo under the outline, so it stands out on a fill of the same colour
        ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor='white',
                             linewidth=2.8, zorder=4.9))
        ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor=color,
                             linewidth=1.2, zorder=5))
        ax.plot([center[0], front[0]], [center[1], front[1]], color=color, linewidth=1.2, zorder=5)

        if box.get('pred_outputs') is None:
            continue
        trajs = view.xy(box['pred_outputs'])                  # (6, 12, 2)
        probs = box.get('pred_probs')
        best = int(np.argmax(probs)) if probs is not None else 0
        for k, traj in enumerate(trajs):
            line = np.vstack([center, traj])
            if k == best:
                ax.plot(line[:, 0], line[:, 1], color=color, linewidth=1.1, zorder=4)
                if np.linalg.norm(line[-1] - center) >= MIN_MOVE:
                    ax.plot([line[-1, 0]], [line[-1, 1]], marker='o', markersize=2.5,
                            color=color, zorder=4)
            elif not top_mode_only:
                ax.plot(line[:, 0], line[:, 1], color=color, linewidth=0.5, alpha=0.35,
                        zorder=3.5)


def save(fig, stem, formats):
    for fmt in formats:
        fig.savefig(f'{stem}.{fmt}', dpi=200, bbox_inches='tight', pad_inches=0.01,
                    facecolor='white')
    plt.close(fig)


def save_legend(stem, formats, with_map=True):
    """One legend for all images: the class colours, the styles and the map layers."""
    classes = [Patch(facecolor=to_rgba(c, GT_FILL_ALPHA), edgecolor=c, linewidth=1.0, label=n)
               for n, c in CLASS_COLORS.items()]
    styles = [
        Patch(facecolor=to_rgba(TEXT_2, GT_FILL_ALPHA), edgecolor='none', label='ground-truth box'),
        Line2D([], [], color=TEXT_2, linewidth=0.9, linestyle=(0, (3, 2)), marker='x',
               markersize=3.5, label='ground-truth future (6 s)'),
        Patch(facecolor='none', edgecolor=TEXT_2, linewidth=1.2, label='predicted box'),
        Line2D([], [], color=TEXT_2, linewidth=1.1, marker='o', markersize=2.5,
               label='most likely trajectory'),
        Line2D([], [], color=TEXT_2, linewidth=0.5, alpha=0.35, label='other modes'),
        Patch(facecolor=EGO, edgecolor=EGO, label='ego vehicle'),
    ]
    rows = [(classes, 1.2), (styles, 2.2)]
    if with_map:
        rows.append(([Patch(facecolor=MAP_FILLS[layer], edgecolor=GRID, linewidth=0.5, label=label)
                      for layer, label in (('drivable_area', 'road, car park'),
                                           ('walkway', 'walkway'),
                                           ('ped_crossing', 'pedestrian crossing'))], 1.2))
    fig = plt.figure(figsize=(7.0, 0.32 * len(rows)))
    kw = dict(frameon=False, fontsize=7, labelcolor=TEXT, columnspacing=1.4, handletextpad=0.5)
    for r, (handles, handlelength) in enumerate(rows):
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1 - r / len(rows)),
                   ncol=len(handles), handlelength=handlelength, **kw)
    save(fig, stem, formats)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', required=True, help='results_nusc.json of an eval run')
    ap.add_argument('--dataroot', default='data/nuscenes')
    ap.add_argument('--version', default='v1.0-trainval')
    ap.add_argument('--out', default=None, help='output dir (default: <results dir>/vis)')
    ap.add_argument('--scenes', nargs='+', default=None,
                    help='draw every keyframe of these scenes instead of --start/--stride/--num_samples')
    ap.add_argument('--start', type=int, default=0, help='first frame (index in the val set)')
    ap.add_argument('--stride', type=int, default=1, help='take every n-th frame')
    ap.add_argument('--num_samples', type=int, default=20)
    ap.add_argument('--range', type=float, default=40.0, help='half-width of the view (m)')
    ap.add_argument('--score_thr', type=float, default=0.0,
                    help='0 draws every box the model wrote, i.e. the boxes EPA counts')
    ap.add_argument('--top_mode_only', action='store_true',
                    help='draw only the most likely of the 6 predicted trajectories')
    ap.add_argument('--no_map', action='store_true', help='leave out the road layout')
    ap.add_argument('--size', type=float, default=3.0, help='image size (inches)')
    ap.add_argument('--formats', nargs='+', default=['png', 'pdf'])
    args = ap.parse_args()

    out = args.out or os.path.join(os.path.dirname(args.results), 'vis')
    os.makedirs(os.path.join(out, 'scenes'), exist_ok=True)

    print('Loading results...')
    with open(args.results) as f:
        results = json.load(f)['results']

    print('Loading nuScenes...')
    from nuscenes.nuscenes import NuScenes
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)

    tokens = list(results)                       # dataset order, the same for every model
    if args.scenes:
        wanted = set(args.scenes)
        tokens = [t for t in tokens
                  if nusc.get('scene', nusc.get('sample', t)['scene_token'])['name'] in wanted]
    else:
        tokens = tokens[args.start::args.stride][:args.num_samples]

    save_legend(os.path.join(out, 'legend'), args.formats, with_map=not args.no_map)
    maps = {}                                    # location -> NuScenesMap, loaded on first use
    index = []
    for i, token in enumerate(tokens):
        scene, frame, description, location = scene_info(nusc, token)
        name = f'{scene}-f{frame:02d}'          # -> <out>/scenes/<name>_gt and _full
        lidar = nusc.get('sample_data', nusc.get('sample', token)['data']['LIDAR_TOP'])
        pose = nusc.get('ego_pose', lidar['ego_pose_token'])   # the pose the boxes were placed with
        view = EgoView(pose['translation'], yaw_of(pose['rotation']))
        gt = gt_objects(nusc, token)
        shapes = None
        if not args.no_map:
            if location not in maps:
                from nuscenes.map_expansion.map_api import NuScenesMap
                print(f'Loading map {location}...')
                maps[location] = NuScenesMap(dataroot=args.dataroot, map_name=location)
            shapes = map_shapes(maps[location], view, args.range)

        for kind in ('gt', 'full'):
            fig, ax = plt.subplots(figsize=(args.size, args.size))
            setup_axes(ax, args.range)
            if shapes is not None:
                draw_map(ax, shapes)
            draw_gt(ax, view, gt, args.range)
            if kind == 'full':
                draw_preds(ax, view, results[token], args.range, args.score_thr, args.top_mode_only)
            draw_ego(ax)
            save(fig, os.path.join(out, 'scenes', f'{name}_{kind}'), args.formats)

        index.append(f'{name}\t{scene}\t{frame}\t{description}\t{token}')
        print(f'[{i + 1}/{len(tokens)}] {name}  ({description})')

    with open(os.path.join(out, 'index.txt'), 'w') as f:
        f.write('frame\tscene\tframe_no\tdescription\tsample_token\n' + '\n'.join(index) + '\n')
    print(f'\nDone. {len(tokens)} frames in {out}/scenes/ (<scene>-f<frame>_gt|_full), '
          f'legend and index.txt in {out}/')


if __name__ == '__main__':
    main()
