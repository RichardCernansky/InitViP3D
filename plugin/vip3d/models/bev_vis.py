"""
BEV feature and heatmap TensorBoard visualizer.
Call visualize_bev() from _forward_single; it logs every VIS_INTERVAL steps (rank-0 only).
Launch viewer:  tensorboard --logdir runs
"""

import torch.distributed as dist

# How often the visualisers fire, counted in visualize_bev() calls.
# Whether they fire at all is the caller's decision (model.debug) --
# this module no longer keeps an enable flag of its own.
VIS_INTERVAL = 20
_CLASS_NAMES = ['car', 'truck', 'bus', 'trailer', 'motorcycle', 'bicycle', 'pedestrian']

_writer        = None
_step          = 0
_gt_bev        = None   # (N,2) numpy array of GT box centres in normalised [0,1] BEV coords
_heatmap       = None   # numpy [K, H, W] sigmoid heatmap (max-class used for overlay)
_top_q_ref     = None   # numpy (K,2) xy [0,1] of top-K heatmap queries
_top_q_idx     = None   # 1-D int64 tensor: indices into query tensor for top-K queries
_smca_attn     = None   # list[num_cams] of numpy (K, H0*W0) — per-camera attention for top-K
_smca_gauss    = None   # list[num_cams] of numpy (K, H0*W0) — raw Gaussian mask for top-K
_smca_feat_hw  = None   # (H0, W0) feature map size used by SMCA
_lidar_samples = None   # numpy (K, heads, P, 2): top-K queries' LiDAR BEV sampling points, [0,1]
_lidar_ref_z   = None   # numpy (K,): their height, normalised [0,1]
_lidar_pc_range = None  # [x_min, y_min, z_min, x_max, y_max, z_max] to make the points metric
_lidar_step    = None   # _step the samples were stored at, so a stale set is never drawn


def set_gt_bev(xy_norm):
    """Store GT box centres so visualize_lidar_bev_attn() can overlay them.
    xy_norm: numpy/tensor (N,2), x and y already normalised to [0,1] in BEV space.
    """
    global _gt_bev
    import numpy as np
    _gt_bev = np.asarray(xy_norm) if xy_norm is not None else None


def set_heatmap(hm):
    """Store heatmap so visualize_lidar_bev_attn() can show it as a second panel.
    hm: Tensor [B, K, H, W] pre-sigmoid logits or None.
    """
    global _heatmap
    if hm is None:
        _heatmap = None
    else:
        _heatmap = hm[0].detach().float().sigmoid().cpu().numpy()  # [K, H, W]


def set_top_queries(ref_pts, indices):
    """Store top-K heatmap query positions and their indices in the query tensor.
    ref_pts : Tensor [K, 3]  normalised [0,1] BEV coords
    indices : Tensor [K]     integer indices into the full query tensor
    """
    global _top_q_ref, _top_q_idx
    import torch, numpy as np
    _top_q_ref = ref_pts[:, :2].sigmoid().detach().cpu().numpy()   # [K, 2] → [0,1] for scatter
    _top_q_idx = indices.detach().cpu()                             # [K] int tensor


def store_smca_attn(attn_per_cam, H0, W0):
    """Called from SMCACrossAtten after the camera loop.
    attn_per_cam : list[num_cams] of Tensor [K, H0*W0]  (top-K queries only)
    H0, W0       : feature-map spatial dimensions
    """
    global _smca_attn, _smca_feat_hw
    import numpy as np
    _smca_attn    = [a.detach().cpu().numpy() for a in attn_per_cam]
    _smca_feat_hw = (H0, W0)


def store_smca_gauss(gauss_per_cam, H0, W0):
    """Called from SMCACrossAtten before the camera loop.
    gauss_per_cam : list[num_cams] of Tensor [K, H0*W0]  raw Gaussian mask for top-K queries
    H0, W0        : feature-map spatial dimensions
    """
    global _smca_gauss, _smca_feat_hw
    _smca_gauss   = [g.detach().cpu().numpy() for g in gauss_per_cam]
    _smca_feat_hw = (H0, W0)


def store_lidar_samples(samples_xy, ref_z, pc_range):
    """Called from the LiDAR BEV cross-attention for the top-K queries.
    samples_xy : Tensor [K, heads, P, 2]  sampling locations, normalised [0,1] BEV;
                 point 0 of every head is the reference point
    ref_z      : Tensor [K]               query height, normalised [0,1]
    pc_range   : [x_min, y_min, z_min, x_max, y_max, z_max]
    """
    global _lidar_samples, _lidar_ref_z, _lidar_pc_range, _lidar_step
    _lidar_samples  = samples_xy.detach().float().cpu().numpy()
    _lidar_ref_z    = ref_z.detach().float().cpu().numpy()
    _lidar_pc_range = list(pc_range)
    _lidar_step     = _step


def visualize_sampling_points(heatmap, img, img_metas, zoom_cells=6, n_zoom=4):
    """Two TensorBoard panels showing where the top-K queries read the LiDAR
    BEV map. Solid cyan = the reference point, hollow rings = the learned
    offset points, one colour per head.

    bev/sampling_points_bev : BEV heatmap (max class) with the points, then
        close-ups of +-zoom_cells cells around the first n_zoom queries (only
        with offsets: they span a cell or two and sit under the query dot on
        the full map)
    bev/sampling_points_cam : the camera images with the same points projected
        at the query's height (the BEV points have none of their own)

    heatmap   : Tensor [B, K_cls, H, W]  pre-sigmoid logits
    img       : Tensor [num_cam, 3, H_img, W_img]  mean-subtracted BGR, or None
    img_metas : the frame's img_metas (lidar2img), or None
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    if _step % VIS_INTERVAL != 0:
        return
    if _lidar_samples is None or _lidar_step != _step:
        return

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    writer = _get_writer()
    step   = _step
    xy = _lidar_samples                                   # [K, Hh, P, 2] in [0,1]
    K, Hh, P, _ = xy.shape
    colors = plt.cm.tab10(np.arange(Hh) % 10)

    def _centre(ax, x, y, s):
        ax.scatter(x, y, s=s, c='cyan', edgecolors='black', linewidths=0.5,
                   zorder=5, label='reference point')

    def _offsets(ax, x_of_h, y_of_h, s):
        for h in range(Hh):
            ax.scatter(x_of_h(h), y_of_h(h), s=s, facecolors='none',
                       edgecolors=[colors[h]], linewidths=1.2, zorder=4,
                       label=f'head {h} offsets')

    def _legend(ax):
        # white text on a dark box: the heatmap background is dark blue
        ax.legend(loc='upper right', fontsize=8, labelcolor='white',
                  facecolor='black', framealpha=0.6, edgecolor='white')

    hm = heatmap[0].detach().float().sigmoid().cpu().numpy()  # [K_cls, H, W]
    bg = hm.max(axis=0)
    bg = bg / (bg.max() + 1e-6)
    H_bev, W_bev = bg.shape

    # ── Image 1: heatmap + close-ups ─────────────────────────────────────────
    nz = min(n_zoom, K) if P > 1 else 0
    fig, axes = plt.subplots(1, nz + 1, figsize=(6 * (nz + 1), 6), squeeze=False)
    axes = axes[0]

    ax = axes[0]
    ax.imshow(bg, cmap='jet', origin='lower', extent=[0, 1, 0, 1],
              aspect='auto', vmin=0, vmax=1)
    if P > 1:
        _offsets(ax, lambda h: xy[:, h, 1:, 0].ravel(), lambda h: xy[:, h, 1:, 1].ravel(), 10)
    _centre(ax, xy[:, 0, 0, 0], xy[:, 0, 0, 1], 30)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(f'Heatmap + top-{K} queries  step={step}')
    ax.set_xlabel('x (norm BEV)'); ax.set_ylabel('y (norm BEV)')

    half_x, half_y = zoom_cells / W_bev, zoom_cells / H_bev
    for j in range(nz):
        ax = axes[j + 1]
        cx, cy = xy[j, 0, 0]
        ax.imshow(bg, cmap='jet', origin='lower', extent=[0, 1, 0, 1],
                  aspect='auto', vmin=0, vmax=1, interpolation='nearest')
        _offsets(ax, lambda h: xy[j, h, 1:, 0], lambda h: xy[j, h, 1:, 1], 90)
        _centre(ax, [cx], [cy], 150)
        ax.set_xlim(cx - half_x, cx + half_x); ax.set_ylim(cy - half_y, cy + half_y)
        ax.set_title(f'Query {j}  (+-{zoom_cells} BEV cells)')
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            _legend(ax)

    fig.tight_layout()
    writer.add_figure('bev/sampling_points_bev', fig, global_step=step)
    plt.close(fig)

    # ── Image 2: cameras with the projected points ───────────────────────────
    img_np, l2i = None, None
    if img is not None and img_metas:
        try:
            l2i = np.asarray(img_metas[0]['lidar2img'], dtype=np.float64)  # [N, 4, 4]
            img_np = img.detach().cpu().float().numpy()                     # [N, 3, H, W]
        except (KeyError, TypeError, IndexError):
            img_np, l2i = None, None
    num_cams_vis = 0 if img_np is None else min(img_np.shape[0], len(l2i), 3)

    if num_cams_vis:
        pc = _lidar_pc_range
        x = xy[..., 0] * (pc[3] - pc[0]) + pc[0]                          # [K, Hh, P]
        y = xy[..., 1] * (pc[4] - pc[1]) + pc[1]
        z = np.broadcast_to((_lidar_ref_z * (pc[5] - pc[2]) + pc[2])[:, None, None], x.shape)
        pts = np.stack([x, y, z, np.ones_like(x)], axis=-1)               # [K, Hh, P, 4]
        mean = np.array([103.530, 116.280, 123.675], dtype=np.float32).reshape(3, 1, 1)

        fig, axes = plt.subplots(1, num_cams_vis, figsize=(6 * num_cams_vis, 6), squeeze=False)
        axes = axes[0]
        for cam_i in range(num_cams_vis):
            ax = axes[cam_i]
            cam_rgb = (img_np[cam_i] + mean).clip(0, 255).astype(np.uint8)[::-1].transpose(1, 2, 0)
            H_img, W_img = cam_rgb.shape[:2]
            cam = pts @ l2i[cam_i].T                                      # [K, Hh, P, 4]
            depth = cam[..., 2]
            u = cam[..., 0] / np.maximum(depth, 1e-5)
            v = cam[..., 1] / np.maximum(depth, 1e-5)
            ok = (depth > 1e-5) & (u >= 0) & (u < W_img) & (v >= 0) & (v < H_img)
            ax.imshow(cam_rgb)
            if P > 1:
                _offsets(ax, lambda h: u[:, h, 1:][ok[:, h, 1:]],
                         lambda h: v[:, h, 1:][ok[:, h, 1:]], 25)
            m = ok[:, 0, 0]
            _centre(ax, u[:, 0, 0][m], v[:, 0, 0][m], 40)
            ax.set_xlim(0, W_img); ax.set_ylim(H_img, 0)
            ax.set_title(f'Sampling points  Cam {cam_i}  step={step}')
            ax.axis('off')

        fig.tight_layout()
        writer.add_figure('bev/sampling_points_cam', fig, global_step=step)
        plt.close(fig)

    writer.flush()


def visualize_train_smca(heatmap, img):
    """New TensorBoard panel bev/train_smca.
    Left panel : BEV heatmap (max class) + top-K query dots.
    Right panels: per-camera image with SMCA attention heatmap overlaid.

    heatmap : Tensor [B, K_cls, H, W]  pre-sigmoid logits
    img     : Tensor [B, num_cam, 3, H_img, W_img]  normalised BGR (mean-only)
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    if _step % VIS_INTERVAL != 0:
        return
    if _top_q_ref is None or _smca_attn is None:
        return

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2

    writer   = _get_writer()
    step     = _step
    num_cams = len(_smca_attn)
    H0, W0   = _smca_feat_hw

    num_cams_vis = min(num_cams, img.shape[0], 3)
    # 2 rows: row 0 = overlay, row 1 = pure attention; col 0 = BEV heatmap
    fig, axes = plt.subplots(2, num_cams_vis + 1, figsize=(6 * (num_cams_vis + 1), 12))

    # ── Panel [0,0]: BEV heatmap + top-K query dots ──────────────────────────
    hm = heatmap[0].detach().float().sigmoid().cpu().numpy()  # [K_cls, H, W]
    bg = hm.max(axis=0)
    bg = bg / (bg.max() + 1e-6)
    axes[0, 0].imshow(bg, cmap='jet', origin='lower',
                      extent=[0, 1, 0, 1], aspect='auto', vmin=0, vmax=1)
    axes[0, 0].scatter(_top_q_ref[:, 0], _top_q_ref[:, 1],
                       c='cyan', s=30, zorder=3, edgecolors='black', linewidths=0.3,
                       label=f'top-{len(_top_q_ref)} queries')
    axes[0, 0].set_title(f'Heatmap + top-{len(_top_q_ref)} queries  step={step}')
    axes[0, 0].set_xlabel('x (norm BEV)'); axes[0, 0].set_ylabel('y (norm BEV)')
    axes[0, 0].legend(fontsize=7)
    axes[1, 0].axis('off')

    # ── BGR image denorm ──────────────────────────────────────────────────────
    img_np = img.detach().cpu().float().numpy()
    mean   = np.array([103.530, 116.280, 123.675], dtype=np.float32).reshape(3, 1, 1)
    print(f'[bev_vis] img shape={img.shape}, img_np.shape={img_np.shape}, smca_cams={num_cams}')
    if img_np.shape[0] > 1:
        diff01 = np.abs(img_np[0] - img_np[1]).mean()
        print(f'[bev_vis] mean pixel diff cam0 vs cam1: {diff01:.2f}')
    num_cams_vis = min(num_cams, img_np.shape[0], 3)

    for cam_i in range(num_cams_vis):
        cam_bgr = (img_np[cam_i] + mean).clip(0, 255).astype(np.uint8)
        cam_rgb = cam_bgr[::-1].transpose(1, 2, 0)          # [H_img, W_img, 3]
        H_img, W_img = cam_rgb.shape[:2]

        attn = _smca_attn[cam_i]                             # [K, H0*W0]
        attn_map = attn.max(axis=0).reshape(H0, W0)         # [H0, W0]
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-6)
        attn_up  = cv2.resize(attn_map, (W_img, H_img), interpolation=cv2.INTER_LINEAR)

        # Row 0: overlaid on image
        axes[0, cam_i + 1].imshow(cam_rgb)
        axes[0, cam_i + 1].imshow(attn_up, cmap='hot', alpha=0.5, vmin=0, vmax=1)
        axes[0, cam_i + 1].set_title(f'Cam {cam_i}  step={step}')
        axes[0, cam_i + 1].axis('off')

        # Row 1: pure attention only
        axes[1, cam_i + 1].imshow(attn_up, cmap='hot', vmin=0, vmax=1)
        axes[1, cam_i + 1].set_title(f'Cam {cam_i} (pure attn)')
        axes[1, cam_i + 1].axis('off')

    fig.suptitle(f'SMCA attention for top-{len(_top_q_ref)} heatmap queries')
    fig.tight_layout()
    writer.add_figure('bev/train_smca', fig, global_step=step)
    plt.close(fig)
    writer.flush()


def visualize_smca_gauss(img):
    """TensorBoard panel bev/smca_gauss — shows raw Gaussian mask overlaid on camera images.
    With sigma=4M the mask is essentially flat (all white).
    With sigma=5px it is a tight circular blob at the projected 3D box centre.

    img : Tensor [B, num_cam, 3, H_img, W_img]
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    if _step % VIS_INTERVAL != 0:
        return
    if _smca_gauss is None or _top_q_ref is None:
        return

    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import cv2

    writer   = _get_writer()
    step     = _step
    H0, W0   = _smca_feat_hw
    num_cams = len(_smca_gauss)

    # img is [num_cam, 3, H, W] after extract_feat squeezes B=1 dim
    img_np = img.detach().cpu().float().numpy()           # [num_cam, 3, H_img, W_img]
    mean   = np.array([103.530, 116.280, 123.675], dtype=np.float32).reshape(3, 1, 1)
    num_cams_vis = min(num_cams, img_np.shape[0], 3)

    fig, axes = plt.subplots(1, num_cams_vis, figsize=(6 * num_cams_vis, 6))
    if num_cams_vis == 1:
        axes = [axes]

    for cam_i in range(num_cams_vis):
        ax = axes[cam_i]
        cam_bgr = (img_np[cam_i] + mean).clip(0, 255).astype(np.uint8)
        cam_rgb = cam_bgr[::-1].transpose(1, 2, 0)
        H_img, W_img = cam_rgb.shape[:2]

        # max over top-K queries → [H0, W0] → upsample
        gmap = _smca_gauss[cam_i]              # [K, H0*W0]
        gmap_2d = gmap.max(axis=0).reshape(H0, W0)
        # normalise so flat=all-white and peaked=circle visible
        gmap_2d = (gmap_2d - gmap_2d.min()) / (gmap_2d.max() - gmap_2d.min() + 1e-9)
        gmap_up = cv2.resize(gmap_2d, (W_img, H_img), interpolation=cv2.INTER_LINEAR)

        ax.imshow(cam_rgb)
        ax.imshow(gmap_up, cmap='hot', alpha=0.6, vmin=0, vmax=1)
        sigma_mean = _smca_gauss[cam_i].mean()
        ax.set_title(f'Gaussian mask  Cam {cam_i}  σ_raw≈{sigma_mean:.1e}  step={step}')
        ax.axis('off')

    fig.suptitle(f'Raw SMCA Gaussian mask (sigma=4M→flat  sigma=5px→circle)')
    fig.tight_layout()
    writer.add_figure('bev/smca_gauss', fig, global_step=step)
    plt.close(fig)
    writer.flush()


def _get_writer():
    global _writer
    if _writer is None:
        # torch.utils.tensorboard breaks on setuptools >= 60 (distutils.version removed)
        import distutils, setuptools._distutils.version as _dv  # type: ignore[import]
        distutils.version = _dv
        from torch.utils.tensorboard import SummaryWriter
        # Pillow >= 10 removed ANTIALIAS; tensorboard still calls it internally
        import PIL.Image
        if not hasattr(PIL.Image, 'ANTIALIAS'):
            PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
        _writer = SummaryWriter('runs')
    return _writer


def visualize_bev(bev_feat, heatmap, gt_hm=None):
    """
    Args:
        bev_feat  : Tensor [B, C, H, W]  pts_neck output (raw features)
        heatmap   : Tensor [B, K, H, W]  heatmap_head output (pre-sigmoid logits)
        gt_hm     : Tensor [K, H, W]     GT Gaussian heatmap, or None during val/test
    """
    global _step
    _step += 1

    if dist.is_initialized() and dist.get_rank() != 0:
        return
    if _step % VIS_INTERVAL != 0:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    writer = _get_writer()
    step   = _step

    # ── BEV features: mean across channels ──────────────────────────────────
    feat = bev_feat[0].detach().float().cpu()          # [C, H, W]
    feat_mean = feat.mean(0).numpy()                   # [H, W]
    feat_mean = (feat_mean - feat_mean.min()) / (feat_mean.ptp() + 1e-6)

    fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    im = ax.imshow(feat_mean, cmap='jet', origin='lower', vmin=0, vmax=1)
    ax.set_title(f'BEV feat mean  step={step}')
    ax.axis('off')
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    writer.add_figure('bev/features', fig, global_step=step)
    plt.close(fig)

    # ── Predicted heatmap: max + per-class ──────────────────────────────────
    hm_pred = heatmap[0].detach().float().sigmoid().cpu().numpy()  # [K, H, W]
    # pred: auto-scale so structure is visible even when all values are small
    _log_heatmap_grid(writer, hm_pred, f'Pred heatmap  step={step}', 'bev/heatmap_pred', step, fixed_scale=False)

    # ── GT heatmap (training only) ───────────────────────────────────────────
    if gt_hm is not None:
        gt = gt_hm.detach().float().cpu().numpy()      # [K, H, W]
        _log_heatmap_grid(writer, gt, f'GT heatmap  step={step}', 'bev/heatmap_gt', step, fixed_scale=True)

    writer.flush()


def visualize_lidar_bev_attn(bev_feat, reference_points, sample_xy=None, attn_w=None):
    """Visualize deformable BEV attention: query positions, sampling points, GT overlay.

    Args:
        bev_feat         : Tensor [B, C, H, W]    raw BEV feature map
        reference_points : Tensor [B, N, 3]        query ref pts in normalised [0,1] BEV
        sample_xy        : Tensor [B, N, P, 2]     deformable sampling locations [0,1]
        attn_w           : Tensor [B, N, P]        softmax attention weights per sampling pt
    """
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    if _step % VIS_INTERVAL != 0:
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    writer = _get_writer()
    step   = _step

    ref = reference_points[0, :, :2].detach().cpu().numpy()    # [N, 2]

    if _heatmap is not None:
        bg = _heatmap.max(axis=0)                               # [H, W] max over classes
        bg = bg / (bg.max() + 1e-6)                            # normalise to [0,1] like training vis
        cmap = 'jet'
        title_bg = 'Pred heatmap'
    else:
        bg = bev_feat[0].detach().float().cpu().mean(0).numpy()
        bg = (bg - bg.min()) / (bg.ptp() + 1e-6)
        cmap = 'gray'
        title_bg = 'BEV feat'

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 8))

    def _show_hm(ax):
        ax.imshow(bg, cmap=cmap, origin='lower',
                  extent=[0, 1, 0, 1], aspect='auto', vmin=0, vmax=1)
        ax.set_xlabel('x (normalised BEV)')
        ax.set_ylabel('y (normalised BEV)')

    # Panel 1: GT heatmap only
    _show_hm(ax1)
    ax1.set_title(f'{title_bg}  step={step}')

    # Panel 2: GT heatmap + queries
    _show_hm(ax2)
    ax2.scatter(ref[:, 0], ref[:, 1], c='cyan', s=8, alpha=0.8,
                edgecolors='none', label=f'queries (N={len(ref)})', zorder=3)
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 1)
    ax2.set_title(f'{title_bg} + queries  step={step}')
    ax2.legend(loc='upper right', fontsize=7, markerscale=1.5)

    # Panel 3: GT heatmap + queries + GT stars
    _show_hm(ax3)
    ax3.scatter(ref[:, 0], ref[:, 1], c='cyan', s=8, alpha=0.8,
                edgecolors='none', label=f'queries (N={len(ref)})', zorder=3)
    if _gt_bev is not None and len(_gt_bev) > 0:
        ax3.scatter(_gt_bev[:, 0], _gt_bev[:, 1],
                    marker='*', c='lime', s=150, zorder=5,
                    edgecolors='black', linewidths=0.4,
                    label=f'GT boxes (n={len(_gt_bev)})')
    ax3.set_xlim(0, 1); ax3.set_ylim(0, 1)
    ax3.set_title(f'{title_bg} + queries + GT  step={step}')
    ax3.legend(loc='upper right', fontsize=7, markerscale=1.5)
    fig.tight_layout()
    writer.add_figure('bev/lidar_attn', fig, global_step=step)
    plt.close(fig)


def _log_heatmap_grid(writer, hm, title, tag, step, fixed_scale=True):
    """hm: numpy [K, H, W]. fixed_scale=True uses vmin=0,vmax=1; False auto-scales per map."""
    import matplotlib.pyplot as plt

    K      = hm.shape[0]
    ncols  = 4
    nrows  = (K + 1 + ncols - 1) // ncols   # +1 for the max map

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3, nrows * 3))
    axes = axes.flatten()

    hm_max = hm.max(axis=0)
    vmax0 = 1.0 if fixed_scale else max(hm_max.max(), 1e-6)
    axes[0].imshow(hm_max, cmap='jet', origin='lower', vmin=0, vmax=vmax0)
    axes[0].set_title(f'max  (peak={hm_max.max():.3f})')
    axes[0].axis('off')

    names = _CLASS_NAMES[:K]
    for i, name in enumerate(names):
        vmax = 1.0 if fixed_scale else max(hm[i].max(), 1e-6)
        axes[i + 1].imshow(hm[i], cmap='jet', origin='lower', vmin=0, vmax=vmax)
        axes[i + 1].set_title(name)
        axes[i + 1].axis('off')

    for j in range(K + 1, len(axes)):
        axes[j].axis('off')

    fig.suptitle(title)
    fig.tight_layout()
    writer.add_figure(tag, fig, global_step=step)
    plt.close(fig)
