"""
3D Point Cloud Hole Filling via Dual-Axis Slicing & RBF Scaffold Surface Interpolation

Algorithm Pipeline:
  1. Statistical Outlier Removal (SOR)
  2. Axis Selection via Variance Detecter
  3. Dual-Axis Slicing & 1D Gap Detection
  4. Slice-by-Slice 2D Linear Scaffolding
  5. Dense Point Filling and RBF Surface Interpolation
"""

import numpy as np
from scipy.spatial import cKDTree, KDTree
from scipy.interpolate import RBFInterpolator
from collections import defaultdict


# =============================================================================
# 1. STATISTICAL OUTLIER REMOVAL
# =============================================================================

def statistical_outlier_removal(points, k=10, std_multiplier=2.0):
    """
    Remove isolated noise points using Statistical Outlier Removal.

    For each point, compute mean distance to its k-nearest neighbours.
    Points whose mean distance exceeds (global_mean + std_multiplier * global_std)
    are considered outliers.

    Parameters
    ----------
    points : array-like, shape (N, 3)
    k      : int, number of neighbours (default 10)
    std_multiplier : float, threshold multiplier (default 2.0)

    Returns
    -------
    mask : ndarray of bool, True = inlier
    """
    pts = np.asarray(points)
    if pts.shape[0] == 0:
        return np.array([], dtype=bool)

    tree = KDTree(pts)
    distances, _ = tree.query(pts, k=k + 1)   # includes self at index 0
    mean_dist = distances[:, 1:].mean(axis=1)  # exclude self

    global_mean = mean_dist.mean()
    global_std  = mean_dist.std()
    threshold   = global_mean + std_multiplier * global_std

    mask = mean_dist <= threshold
    return mask


# =============================================================================
# 2. PCA ALIGNMENT – ROTATION TO PRINCIPAL AXES
# =============================================================================

def pca_align(points):
    """
    Perform PCA to find principal axes and rotate the point cloud
    so that the axes of highest variance align with X and Y, 
    and the axis of least variance (surface normal) aligns with Z.

    Returns:
        pts_rotated: points in the new PCA-aligned coordinate system
        rotation_matrix: the 3x3 matrix used for rotation
        mean_pt: the centroid subtracted before rotation
    """
    pts = np.asarray(points)
    mean_pt = np.mean(pts, axis=0)
    pts_centered = pts - mean_pt

    # Compute Covariance Matrix
    cov = np.cov(pts_centered, rowvar=False)

    # Eigenvalues and Eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Sort by eigenvalues descending
    idx = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx]
    
    # Ensure a right-handed coordinate system
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1

    # Rotate points
    pts_rotated = pts_centered @ eigenvectors

    return pts_rotated, eigenvectors, mean_pt


def apply_inverse_pca(points_rotated, rotation_matrix, mean_pt):
    """Map points back from PCA space to original 3D space."""
    return (points_rotated @ rotation_matrix.T) + mean_pt


def compute_variance_along_axes(points):
    """Return variance for each axis sorted descending (legacy wrapper)."""
    pts = np.asarray(points)
    variances = {
        'X': float(np.var(pts[:, 0])),
        'Y': float(np.var(pts[:, 1])),
        'Z': float(np.var(pts[:, 2])),
    }
    sorted_axes = sorted(variances, key=variances.get, reverse=True)
    return sorted_axes[0], sorted_axes[1], sorted_axes[2], variances


AXIS_TO_COL = {'X': 0, 'Y': 1, 'Z': 2}


def axis_col(axis_name):
    return AXIS_TO_COL[axis_name]


# =============================================================================
# 3. DUAL-AXIS SLICING & 1D GAP DETECTION
# =============================================================================

def bin_points_along_axis(points, slice_axis, slice_thickness):
    """
    Bin points into slices along slice_axis.
    Each slice contains the 2D projection onto the remaining two axes.

    Parameters
    ----------
    points       : array (N, 3)
    slice_axis   : 'X' | 'Y' | 'Z'
    slice_thickness : float

    Returns
    -------
    slices : list of dicts, each with
             'axis_val'  : midpoint of the slice along slice_axis
             'slice_min' : slice start
             'slice_max' : slice end
             'pts_2d'    : (M, 2) projected points in the remaining 2 axes
             'pts_3d'    : (M, 3) original 3D points
    """
    pts = np.asarray(points)
    col = axis_col(slice_axis)
    vals = pts[:, col]
    mn, mx = vals.min(), vals.max()

    slices = []
    cur = mn
    while cur < mx:
        nxt = min(cur + slice_thickness, mx)
        mask = (vals >= cur) & (vals < nxt)
        slice_pts = pts[mask]

        # Project onto the two non-slice axes
        other_cols = [c for c in (0, 1, 2) if c != col]
        pts_2d = slice_pts[:, other_cols]
        slices.append({
            'axis_val': (cur + nxt) / 2.0,
            'slice_min': cur,
            'slice_max': nxt,
            'pts_2d': pts_2d,
            'pts_3d': slice_pts,
        })
        cur += slice_thickness
    return slices


def detect_gaps_in_slice(slice_data, gap_threshold):
    """
    Detect 1D point-to-point gaps within a single slice.

    Sorts points along the first projected axis, computes adjacent distances,
    and flags pairs where dist > gap_threshold as boundary pairs.

    Parameters
    ----------
    slice_data   : dict from bin_points_along_axis
    gap_threshold : float

    Returns
    -------
    gap_pairs_2d : list of (p1_2d, p2_2d, dist) tuples for the projected space
    gap_pairs_3d : list of (p1_3d, p2_3d, dist) tuples in original 3D space
    """
    pts_2d = slice_data['pts_2d']
    pts_3d = slice_data['pts_3d']

    if len(pts_2d) < 2:
        return [], []

    # Sort by first projected axis
    order = np.argsort(pts_2d[:, 0])
    pts_2d_sorted = pts_2d[order]
    pts_3d_sorted = pts_3d[order]

    gap_pairs_2d = []
    gap_pairs_3d = []

    for i in range(len(pts_2d_sorted) - 1):
        p1_2d, p2_2d = pts_2d_sorted[i], pts_2d_sorted[i + 1]
        p1_3d, p2_3d = pts_3d_sorted[i], pts_3d_sorted[i + 1]
        dist = p2_2d[0] - p1_2d[0]   # 1D distance along the sorting axis

        if dist > gap_threshold:
            # Isolation Filter: Check if p1 and p2 have supporting neighbors
            is_valid_left = (i == 0) or ((p1_2d[0] - pts_2d_sorted[i - 1][0]) <= gap_threshold)
            is_valid_right = (i + 1 == len(pts_2d_sorted) - 1) or ((pts_2d_sorted[i + 2][0] - p2_2d[0]) <= gap_threshold)

            if is_valid_left and is_valid_right:
                gap_pairs_2d.append((p1_2d.copy(), p2_2d.copy(), float(dist)))
                gap_pairs_3d.append((p1_3d.copy(), p2_3d.copy(), float(dist)))

    return gap_pairs_2d, gap_pairs_3d


def process_axis(points, primary_axis, slice_thickness, gap_threshold):
    """
    Run full gap detection pipeline for one axis.

    Returns
    -------
    all_gap_pairs_3d : list of (p_left, p_right, dist, axis_val) per slice
    """
    slices = bin_points_along_axis(points, primary_axis, slice_thickness)
    all_gap_pairs_3d = []

    for sl in slices:
        _, gap_pairs_3d = detect_gaps_in_slice(sl, gap_threshold)
        for p_left, p_right, dist in gap_pairs_3d:
            all_gap_pairs_3d.append((p_left, p_right, dist, sl['axis_val']))

    return all_gap_pairs_3d


def deduplicate_gap_pairs(gap_pairs, min_distance):
    """
    Remove near-duplicate gap pairs whose boundary points are too close.

    When slices are thin, the same hole edge gets detected in many
    consecutive slices, producing almost-identical boundary pairs
    that stack on top of each other.

    Algorithm:
    For each pair, compute its midpoint. If a midpoint is within
    min_distance of an already-kept pair's midpoint, skip it.

    Parameters
    ----------
    gap_pairs : list of (p_left, p_right, dist, axis_val)
    min_distance : float, minimum spacing between kept pairs

    Returns
    -------
    filtered : list of (p_left, p_right, dist, axis_val)
    """
    if len(gap_pairs) <= 1:
        return gap_pairs

    # Sort by gap distance descending so we keep the most significant gaps
    sorted_pairs = sorted(gap_pairs, key=lambda x: x[2], reverse=True)

    kept = []
    kept_midpoints = []

    for pair in sorted_pairs:
        p_left, p_right = pair[0], pair[1]
        mid = (np.asarray(p_left) + np.asarray(p_right)) / 2.0

        # Check if too close to any already-kept pair
        too_close = False
        for km in kept_midpoints:
            if np.linalg.norm(mid - km) < min_distance:
                too_close = True
                break

        if not too_close:
            kept.append(pair)
            kept_midpoints.append(mid)

    return kept


def estimate_tangent_2d(pts_2d, point_2d, opposite_2d=None):
    """
    Robust tangent estimation using 2D PCA eigenvalue extraction.
    This avoids math asymptotes (infinity) on vertical surfaces.
    """
    pts = np.asarray(pts_2d, dtype=np.float64)
    point = np.asarray(point_2d, dtype=np.float64)
    
    if len(pts) < 2:
        return np.zeros(2)
        
    behind = pts
def generate_linear_gap_2d(p_left_3d, p_right_3d, num_points=20, slice_axis_idx=0):
    """
    Generate a simple straight line in the XY plane between the gap endpoints.
    The Z value will be predicted by RBF later.
    """
    p_l = np.asarray(p_left_3d)
    p_r = np.asarray(p_right_3d)
    
    other_cols = [c for c in (0, 1, 2) if c != slice_axis_idx]
    
    p_left_2d = p_l[other_cols]
    p_right_2d = p_r[other_cols]
    
    t_vals = np.linspace(0.0, 1.0, num_points)[:, np.newaxis]
    curve_2d = (1.0 - t_vals) * p_left_2d + t_vals * p_right_2d
    
    # Map back to 3D with dummy Z values (to maintain pipeline shape)
    # The actual Z will be replaced by RBF interpolator later
    curve_3d = np.zeros((len(curve_2d), 3))
    curve_3d[:, slice_axis_idx] = (p_l[slice_axis_idx] + p_r[slice_axis_idx]) / 2.0
    for i, col in enumerate(other_cols):
        curve_3d[:, col] = curve_2d[:, i]
        
    return curve_3d


# =============================================================================
# 5. RBF SCAFFOLD SURFACE GENERATION
# =============================================================================

def merge_and_average_points(original, new_points, merge_distance=1e-3):
    """
    Combine original + generated points, averaging near-duplicates.
    Uses KDTree to merge points within merge_distance.
    """
    orig_pts = np.asarray(original)
    if len(new_points) == 0:
        return orig_pts

    new_pts = np.asarray(new_points)
    all_pts = np.vstack([orig_pts, new_pts])
    tree    = KDTree(all_pts)

    merged = []
    used   = np.zeros(len(all_pts), dtype=bool)
    
    for i in range(len(all_pts)):
        if used[i]:
            continue
        
        # Find all points within merge_distance
        indices = tree.query_ball_point(all_pts[i], merge_distance)
        
        # Mark them as used
        used[indices] = True
        
        # Average the cluster
        merged.append(np.mean(all_pts[indices], axis=0))

    return np.array(merged)


# =============================================================================
# 6. SURFACE DENSIFICATION — INTERMEDIATE CURVES & UNIFORM SCATTER
# =============================================================================

def fill_all_gaps_tracked(points, gap_pairs, num_points_per_gap=20,
                          neighbor_k=5, slice_axis_idx=0, avg_spacing=None):
    """
    Like fill_all_gaps but returns individual curves with metadata
    for grouping and surface densification.
    """
    pts_array = np.asarray(points)
    tree = KDTree(pts_array)
    curves = []

    for p_left, p_right, dist, axis_val in gap_pairs:
        _, idx_left  = tree.query(p_left,  k=min(neighbor_k + 1, len(pts_array)))
        _, idx_right = tree.query(p_right, k=min(neighbor_k + 1, len(pts_array)))
        nb_left  = pts_array[[i for i in idx_left  if not np.allclose(pts_array[i], p_left)]]
        nb_right = pts_array[[i for i in idx_right if not np.allclose(pts_array[i], p_right)]]

        n_pts = num_points_per_gap
        if avg_spacing is not None and avg_spacing > 0:
            n_pts = max(3, int(dist / avg_spacing) + 1)

        curve = generate_linear_gap_2d(
            p_left, p_right,
            num_points=n_pts,
            slice_axis_idx=slice_axis_idx
        )
        curves.append({
            'points': curve,
            'axis_val': axis_val,
            'p_left': p_left.copy(),
            'p_right': p_right.copy(),
        })

    return curves


def _resample_curve_3d(curve_pts, n_target):
    """Resample a 3D curve to exactly n_target points via arc-length interpolation."""
    pts = np.asarray(curve_pts)
    if len(pts) == n_target:
        return pts.copy()
    if len(pts) < 2:
        return np.tile(pts[0], (n_target, 1)) if len(pts) >= 1 else np.zeros((n_target, 3))

    diffs = np.diff(pts, axis=0)
    seg_lengths = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lengths)])
    total = cum[-1]
    if total < 1e-15:
        return np.tile(pts[0], (n_target, 1))

    targets = np.linspace(0, total, n_target)
    resampled = np.empty((n_target, 3))
    for i, tl in enumerate(targets):
        idx = min(np.searchsorted(cum, tl, side='right') - 1, len(pts) - 2)
        idx = max(idx, 0)
        frac = (tl - cum[idx]) / seg_lengths[idx] if seg_lengths[idx] > 1e-15 else 0.0
        resampled[i] = (1 - frac) * pts[idx] + frac * pts[idx + 1]
    return resampled


def group_curves_by_hole(curves, slice_axis_idx, avg_spacing):
    """
    Group curves from adjacent slices that fill the same hole.
    Two curves are grouped if their gap midpoints (in non-slice dimensions)
    are within a proximity threshold.
    """
    if len(curves) < 2:
        return []

    other_cols = [c for c in (0, 1, 2) if c != slice_axis_idx]
    sorted_curves = sorted(curves, key=lambda c: c['axis_val'])
    max_dist = avg_spacing * 30

    groups = []
    assigned = set()

    for i in range(len(sorted_curves)):
        if i in assigned:
            continue
        group = [sorted_curves[i]]
        assigned.add(i)

        for j in range(i + 1, len(sorted_curves)):
            if j in assigned:
                continue
            last = group[-1]
            curr = sorted_curves[j]
            mid_last = (last['p_left'][other_cols] + last['p_right'][other_cols]) / 2.0
            mid_curr = (curr['p_left'][other_cols] + curr['p_right'][other_cols]) / 2.0
            if np.linalg.norm(mid_curr - mid_last) < max_dist:
                group.append(curr)
                assigned.add(j)

        if len(group) >= 2:
            groups.append(group)

    return groups


def densify_between_curves(curve_groups, slice_axis_idx, avg_spacing):
    """
    Create intermediate curves and scatter uniform random points
    between adjacent linear curves filling the same hole.

    For each pair of adjacent curves:
      1. Linearly interpolate intermediate curves (avg of endpoints)
      2. Between all rails, bilinear-scatter random points at ~avg_spacing density

    Returns
    -------
    extra_points : ndarray (M, 3)
    """
    extra = []

    for group in curve_groups:
        group.sort(key=lambda c: c['axis_val'])

        for k in range(len(group) - 1):
            pts1 = group[k]['points']
            pts2 = group[k + 1]['points']

            # Resample both curves to the same number of points
            n_target = max(len(pts1), len(pts2), 10)
            r1 = _resample_curve_3d(pts1, n_target)
            r2 = _resample_curve_3d(pts2, n_target)

            # Number of intermediate curves based on slice gap vs avg_spacing
            slice_gap = abs(group[k + 1]['axis_val'] - group[k]['axis_val'])
            n_interp = max(0, int(slice_gap / (avg_spacing * 2.0)) - 1)

            # Build all rails: original + interpolated
            rails = [r1]
            for m in range(1, n_interp + 1):
                t = m / (n_interp + 1)
                rails.append((1 - t) * r1 + t * r2)
            rails.append(r2)

            # Add intermediate curve points (skip originals at index 0 and -1)
            for m in range(1, len(rails) - 1):
                extra.append(rails[m])

            # Scatter uniform random points between adjacent rails
            for r_idx in range(len(rails) - 1):
                ra, rb = rails[r_idx], rails[r_idx + 1]
                for p in range(len(ra) - 1):
                    q00, q10, q01, q11 = ra[p], ra[p+1], rb[p], rb[p+1]
                    # Approximate quad area via cross product of diagonals
                    d1 = q11 - q00
                    d2 = q10 - q01
                    area = 0.5 * np.linalg.norm(np.cross(d1, d2))
                    n_pts = int(area / (avg_spacing ** 2))
                    if n_pts > 0:
                        uv = np.random.uniform(0, 1, (n_pts, 2))
                        u, v = uv[:, 0:1], uv[:, 1:2]
                        pts = ((1-u)*(1-v)*q00 + u*(1-v)*q10 +
                               (1-u)*v*q01 + u*v*q11)
                        extra.append(pts)

    if not extra:
        return np.empty((0, 3))
    return np.vstack(extra)


# =============================================================================
# RADIAL BASIS FUNCTION (RBF) THIN-PLATE SPLINE
# =============================================================================

def apply_rbf_surface_pipeline(pts_clean, gaps_axis1, gaps_axis2, avg_spacing, num_points_per_gap, neighbor_k, verbose=True):
    import warnings
    
    # ---------------------------------------------
    # 1. Gather context and build global RBF Model
    # ---------------------------------------------
    boundary_pts_list = []
    for g in gaps_axis1: boundary_pts_list.extend([g[0], g[1]])
    for g in gaps_axis2: boundary_pts_list.extend([g[0], g[1]])
        
    if not boundary_pts_list:
        return np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 3))
        
    boundary_pts = np.unique(np.array(boundary_pts_list), axis=0)
    
    tree = cKDTree(pts_clean)
    indices = set()
    radius = avg_spacing * 12.0
    
    nearby = tree.query_ball_point(boundary_pts, r=radius)
    for idx_list in nearby:
        indices.update(idx_list)
        
    context_pts = pts_clean[list(indices)]
    
    max_context = 2500
    if len(context_pts) > max_context:
        np.random.seed(42)
        idx = np.random.choice(len(context_pts), max_context, replace=False)
        context_pts = context_pts[idx]
        if verbose: print(f"      [RBF Model] Downsampled context to {max_context} points.")
            
    X_train = context_pts[:, :2] # XY plane
    y_train = context_pts[:, 2]  # Z depth
    
    if verbose: print("      [RBF Model] Fitting Thin-Plate Spline ...")
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        rbf_model = RBFInterpolator(X_train, y_train, kernel='thin_plate_spline', smoothing=0.0)
        
    # ---------------------------------------------
    # 2. Build 2D Scaffolds and Dense Surface in XY
    # ---------------------------------------------
    curves_1 = fill_all_gaps_tracked(pts_clean, gaps_axis1, num_points_per_gap=num_points_per_gap, slice_axis_idx=0, avg_spacing=avg_spacing)
    curves_2 = fill_all_gaps_tracked(pts_clean, gaps_axis2, num_points_per_gap=num_points_per_gap, slice_axis_idx=1, avg_spacing=avg_spacing)
    
    groups_1 = group_curves_by_hole(curves_1, 0, avg_spacing) if curves_1 else []
    groups_2 = group_curves_by_hole(curves_2, 1, avg_spacing) if curves_2 else []
    
    dense_1 = densify_between_curves(groups_1, 0, avg_spacing) if groups_1 else np.empty((0, 3))
    dense_2 = densify_between_curves(groups_2, 1, avg_spacing) if groups_2 else np.empty((0, 3))
    
    # ---------------------------------------------
    # 3. Inject Z depth using RBF Interplator
    # ---------------------------------------------
    scaffold_1_pts = np.vstack([c['points'] for c in curves_1]) if curves_1 else np.empty((0, 3))
    scaffold_2_pts = np.vstack([c['points'] for c in curves_2]) if curves_2 else np.empty((0, 3))
    dense_pts = np.vstack([dense_1, dense_2]) if len(dense_1) or len(dense_2) else np.empty((0, 3))
    
    def project_z(pts2d):
        if len(pts2d) == 0: return np.empty((0, 3))
        xy = pts2d[:, :2]
        z_pred = rbf_model(xy)
        return np.column_stack([xy, z_pred])
        
    final_scaffold_1 = project_z(scaffold_1_pts)
    final_scaffold_2 = project_z(scaffold_2_pts)
    final_dense      = project_z(dense_pts)
    
    return final_scaffold_1, final_scaffold_2, final_dense, scaffold_1_pts, scaffold_2_pts, dense_pts, rbf_model

# =============================================================================
# MAIN PIPELINE
# =============================================================================

def process_point_cloud(points,
                        slice_thickness=None,
                        gap_threshold=None,
                        num_points_per_gap=20,
                        neighbor_k=5,
                        use_sor=True,
                        sor_k=10,
                        sor_std_multiplier=2.0,
                        verbose=True):
    """
    RBF 3D Point Cloud Reconstruction Pipeline
    
    ขั้นตอนการทำงาน:
      1. SOR (Statistical Outlier Removal) กำจัดจุดรบกวนก่อนประมวลผล
      2. PCA (Principal Component Analysis) จัดแกนหมุนให้เข้ารูปเพื่อง่ายต่อการหั่น (Slicing)
      3. Dual-Axis Slicing หั่นพอยต์คลาวด์และหาระยะห่าง (Gap) ตามพิกัด X, Y
      4. RBF Surface Interpolation นำพิกัดขอบรูไปสร้างสมการคลื่นความสูง (Z-Depth) และเติมผิว
    """
    import time as _time
    timings = {}

    pts = np.asarray(points, dtype=np.float64)

    # ---- Step 0: PCA Alignment ----
    t0 = _time.perf_counter()
    if verbose:
        print("[PCA] Aligning point cloud to principal axes...")
    pts_pca, rotation_matrix, mean_pt = pca_align(pts)
    timings['pca'] = _time.perf_counter() - t0

    # ---- Step 1: SOR in PCA Space ----
    t0 = _time.perf_counter()
    if use_sor:
        if verbose:
            print(f"[SOR] Input: {len(pts_pca)} points")
        inlier_mask = statistical_outlier_removal(pts_pca, k=sor_k, std_multiplier=sor_std_multiplier)
        pts_clean   = pts_pca[inlier_mask]
        if verbose:
            print(f"[SOR] After outlier removal: {len(pts_clean)} points  ({len(pts_clean)/len(pts_pca)*100:.1f}%)")
    else:
        inlier_mask = np.ones(len(pts_pca), dtype=bool)
        pts_clean = pts_pca.copy()
        if verbose:
            print(f"[SOR] Skipped (use_sor=False), using all {len(pts_clean)} points.")
    timings['sor'] = _time.perf_counter() - t0

    # ---- Auto-Tuning: KDTree-based avg_point_spacing ----
    t0 = _time.perf_counter()
    if verbose:
        print("[AutoTune] Computing avg_point_spacing via cKDTree (k=2) ...")
    ckdtree = cKDTree(pts_clean)
    nn_distances, _ = ckdtree.query(pts_clean, k=2)   # col-0 is self (dist≈0), col-1 is 1st NN
    avg_point_spacing = float(np.mean(nn_distances[:, 1]))
    if verbose:
        print(f"[AutoTune] avg_point_spacing = {avg_point_spacing:.6f}")

    if slice_thickness is None:
        slice_thickness = avg_point_spacing * 2.0
    if gap_threshold is None:
        gap_threshold = avg_point_spacing * 5.0
    timings['auto_tune'] = _time.perf_counter() - t0

    # In PCA space, the primary/secondary/thickness axes are 0, 1, 2 (X, Y, Z)
    axis_1, axis_2, axis_3 = 'X', 'Y', 'Z'

    # ---- Step 2: Gap detection (Slicing in 2 Axes) ----
    t0 = _time.perf_counter()
    if verbose:
        print(f"[Axis1] Processing {axis_1}-axis slicing (Primary Scaffold) ...")
    primary_gaps = process_axis(pts_clean, axis_1, slice_thickness, gap_threshold)

    if verbose:
        print(f"[Axis2] Processing {axis_2}-axis slicing (Secondary Scaffold) ...")
    secondary_gaps = process_axis(pts_clean, axis_2, slice_thickness, gap_threshold)
    
    # Apply 3D Isolation Filter via cKDTree boundary neighboring check
    def filter_gaps_by_boundary_neighbors(gaps, radius):
        if not gaps:
            return []
            
        all_bnd_pts = []
        for g in gaps:
            all_bnd_pts.append(g[0])
            all_bnd_pts.append(g[1])
            
        tree = cKDTree(np.array(all_bnd_pts))
        valid_gaps = []
        
        for g in gaps:
            p_left, p_right, dist, axis_val = g
            # Check if left point and right point have other boundary points nearby
            neighbors_left = tree.query_ball_point(p_left, radius)
            neighbors_right = tree.query_ball_point(p_right, radius)
            
            # If > 1, it means it has neighbors other than itself
            if len(neighbors_left) > 1 and len(neighbors_right) > 1:
                valid_gaps.append(g)
                
        return valid_gaps

    radius_filter = slice_thickness * 2.0
    primary_gaps = filter_gaps_by_boundary_neighbors(primary_gaps, radius_filter)
    secondary_gaps = filter_gaps_by_boundary_neighbors(secondary_gaps, radius_filter)
    
    timings['gap_detection'] = _time.perf_counter() - t0

    # ---- Step 3: RBF Surface Reconstruction ----
    t0 = _time.perf_counter()
    
    if verbose:
        print(f"[Fill] Injecting 2D Scaffolds to RBF Thin-Plate Spline Engine ...")
        
    scaffold_1_pca, scaffold_2_pca, dense_pca, scaffold_1_lin_pca, scaffold_2_lin_pca, dense_lin_pca, rbf_model = apply_rbf_surface_pipeline(
        pts_clean, primary_gaps, secondary_gaps, avg_point_spacing, num_points_per_gap, neighbor_k, verbose=verbose
    )
        
    timings['fill'] = _time.perf_counter() - t0

    # ---- Step 4: Inverse Transform back to Original Space ----
    t0 = _time.perf_counter()
    if verbose:
        print("[PCA] Mapping results back to original coordinate system...")

    pts_clean_orig = apply_inverse_pca(pts_clean, rotation_matrix, mean_pt)

    scaffold_1_orig = apply_inverse_pca(scaffold_1_pca, rotation_matrix, mean_pt) if len(scaffold_1_pca) > 0 else np.empty((0,3))
    scaffold_2_orig = apply_inverse_pca(scaffold_2_pca, rotation_matrix, mean_pt) if len(scaffold_2_pca) > 0 else np.empty((0,3))
    dense_orig      = apply_inverse_pca(dense_pca, rotation_matrix, mean_pt) if len(dense_pca) > 0 else np.empty((0,3))

    rbf_all_orig = np.vstack([scaffold_1_orig, scaffold_2_orig, dense_orig]) if len(scaffold_1_orig) or len(scaffold_2_orig) or len(dense_orig) else np.empty((0,3))
    
    # Inverse transform the linear (pre-RBF) scaffolds
    lin_1_orig = apply_inverse_pca(scaffold_1_lin_pca, rotation_matrix, mean_pt) if len(scaffold_1_lin_pca) > 0 else np.empty((0,3))
    lin_2_orig = apply_inverse_pca(scaffold_2_lin_pca, rotation_matrix, mean_pt) if len(scaffold_2_lin_pca) > 0 else np.empty((0,3))
    dense_lin_orig = apply_inverse_pca(dense_lin_pca, rotation_matrix, mean_pt) if len(dense_lin_pca) > 0 else np.empty((0,3))

    # Convert gap boundary points back to original space
    def get_boundary_pts_orig(gaps):
        if not gaps:
            return np.empty((0, 3))
        b_pts_pca = []
        for p_left, p_right, _, _ in gaps:
            b_pts_pca.append(p_left)
            b_pts_pca.append(p_right)
        b_pts_pca = np.array(b_pts_pca)
        return apply_inverse_pca(b_pts_pca, rotation_matrix, mean_pt)

    boundary_pts_axis1_orig = get_boundary_pts_orig(primary_gaps)
    boundary_pts_axis2_orig = get_boundary_pts_orig(secondary_gaps)
    boundary_pts_all_orig = np.vstack([boundary_pts_axis1_orig, boundary_pts_axis2_orig]) if len(boundary_pts_axis1_orig) or len(boundary_pts_axis2_orig) else np.empty((0,3))

    # Merge in original space with a dynamic merge distance based on average spacing
    merge_dist = avg_point_spacing * 0.2
    merged_orig = merge_and_average_points(pts_clean_orig, rbf_all_orig, merge_distance=merge_dist)
    timings['merge'] = _time.perf_counter() - t0
    timings['total'] = sum(timings.values())

    if verbose:
        print(f"[Merge] merge_distance={merge_dist:.6f}")
        print(f"[Merge] Final point count: {len(merged_orig)}")
        print(f"[Timing] {timings}")

    return {
        'original_inlier_points': pts_clean_orig,
        'scaffold_pts_axis1': scaffold_1_orig,
        'scaffold_pts_axis2': scaffold_2_orig,
        'dense_surface_pts': dense_orig,
        'linear_scaffold_1': lin_1_orig,
        'linear_scaffold_2': lin_2_orig,
        'linear_dense': dense_lin_orig,
        'rbf_model': rbf_model,
        'combined_fill_pts': rbf_all_orig,
        'boundary_pts_axis1': boundary_pts_axis1_orig,
        'boundary_pts_axis2': boundary_pts_axis2_orig,
        'combined_boundary_pts': boundary_pts_all_orig,
        'merged_points': merged_orig,
        'axis_1': axis_1,
        'axis_2': axis_2,
        'axis_3': axis_3,
        'variances': {'PCA_X': 0, 'PCA_Y': 0, 'PCA_Z': 0},
        'gaps_axis1': primary_gaps,
        'gaps_axis2': secondary_gaps,
        'inlier_mask': inlier_mask,
        'num_filled': len(rbf_all_orig),
        'avg_point_spacing': avg_point_spacing,
        'slice_thickness': slice_thickness,
        'gap_threshold': gap_threshold,
        'timings': timings,
        'pts_clean_pca': pts_clean,
        'rotation_matrix': rotation_matrix,
        'mean_pt': mean_pt,
    }


# =============================================================================
# CLI (Command Line Interface)
# =============================================================================

if __name__ == '__main__':
    import argparse, os

    parser = argparse.ArgumentParser(description='RBF 3D Point Cloud Reconstruction')
    parser.add_argument('input',  help='Input .xyz / .txt point cloud file')
    parser.add_argument('-o', '--output', default=None, help='Output .xyz file (default: <input>_filled.xyz)')
    parser.add_argument('--slice_thickness', type=float, default=None)
    parser.add_argument('--gap_threshold',    type=float, default=None)
    parser.add_argument('--num_points',       type=int,   default=20)
    parser.add_argument('--no_sor',           action='store_true', help='Disable Statistical Outlier Removal')
    args = parser.parse_args()

    # Load points
    try:
        data = np.loadtxt(args.input)
        points = data[:, :3]
    except Exception as e:
        print(f"Error loading {args.input}: {e}")
        exit(1)

    result = process_point_cloud(
        points,
        slice_thickness=args.slice_thickness,
        gap_threshold=args.gap_threshold,
        num_points_per_gap=args.num_points,
        use_sor=not args.no_sor,
    )

    # Save output
    out_path = args.output or (os.path.splitext(args.input)[0] + '_rbf_filled.xyz')
    np.savetxt(out_path, result['merged_points'], fmt='%.8f %.8f %.8f')
    print(f'Done! Saved → {out_path} ({len(result["merged_points"])} points)')
