# utils/eikonal_distance.py
"""
Modular Eikonal Distance Transform and Medial Skeleton Pruning.

Computes the continuous viscosity solution to the Eikonal equation:
    ||grad T(x)|| = 1,   T(x) = 0 for x in S,
propagating outward from the pruned main medial skeleton spine S
to the instance boundary within the instance mask.

Includes:
1. extract_main_medial_skeleton: Computes topological skeleton and strips branches,
   leaving strictly the dominant backbone / main medial spine.
2. solve_eikonal_fast_sweeping: Vectorized Fast Sweeping Method (FSM) solving
    ||grad T|| = 1 strictly inside an arbitrary 2D domain.
3. compute_skeleton_eikonal_distance: High-level per-instance runner returning
   all intermediate masks, skeletons, and the continuous distance field.
"""

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import scipy.ndimage as ndi
from skimage.morphology import skeletonize


def extract_main_medial_skeleton(
    binary_mask: np.ndarray,
    min_branch_length: int = 5,
) -> Dict[str, Any]:
    """
    Extracts the main medial skeleton spine from a binary instance mask using
    iterative graph leaf/branch pruning (removing terminal spurs until strictly
    the dominant unbranched backbone remains).

    Args:
        binary_mask: 2D boolean or binary integer array [H, W].
        min_branch_length: Maximum length of terminal spur/twigs to prune, or
            if negative/large, prunes iteratively back to the primary unbranched path.

    Returns:
        dict:
            - "raw_skeleton": 2D boolean array of the full topological skeleton.
            - "main_spine": 2D boolean array containing strictly the unbranched main spine.
            - "endpoints": List of (row, col) coordinates of the spine ends.
            - "branch_points": List of (row, col) coordinates where branches met the skeleton.
            - "spine_coords": Ordered or unordered list of (row, col) along the main spine.
    """
    mask = (binary_mask > 0).astype(np.uint8)
    if not np.any(mask):
        empty = np.zeros_like(mask, dtype=bool)
        return {
            "raw_skeleton": empty,
            "main_spine": empty,
            "endpoints": [],
            "branch_points": [],
            "spine_coords": [],
        }

    # 1. Topological skeletonization (1-pixel wide, Lee's method preserves topology)
    raw_skel = skeletonize(mask, method="lee").astype(bool)
    if not np.any(raw_skel):
        raw_skel = mask.astype(bool)

    skel_pts = np.argwhere(raw_skel)
    if len(skel_pts) <= 2:
        return {
            "raw_skeleton": raw_skel,
            "main_spine": raw_skel,
            "endpoints": [tuple(p) for p in skel_pts],
            "branch_points": [],
            "spine_coords": [tuple(p) for p in skel_pts],
        }

    # 2. Iterative Graph Pruning of Branch Spurs
    # Construct adjacency graph from skeleton pixels
    pt_to_idx = {tuple(pt): i for i, pt in enumerate(skel_pts)}
    num_pts = len(skel_pts)
    adj: Dict[int, set] = {i: set() for i in range(num_pts)}

    for i, (r, c) in enumerate(skel_pts):
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nr, nc = r + dr, c + dc
                if (nr, nc) in pt_to_idx:
                    j = pt_to_idx[(nr, nc)]
                    adj[i].add(j)

    # Record initial branch points (degree >= 3)
    initial_branch_indices = [i for i in range(num_pts) if len(adj[i]) >= 3]
    branch_pts = [tuple(skel_pts[i]) for i in initial_branch_indices]

    # Iterative Leaf / Branch Pruning Algorithm:
    # Repeatedly trace branches from degree-1 endpoints to their junction (branch point).
    # Prune the shorter branch at each junction until only a single unbranched path (spine) remains.
    alive = set(range(num_pts))

    while True:
        # Recompute degrees of currently alive nodes
        degrees = {u: len(adj[u] & alive) for u in alive}
        branch_nodes = [u for u in alive if degrees[u] >= 3]

        if not branch_nodes:
            # No junctions remain! The skeleton is completely unbranched (or empty/ring)
            break

        # For each leaf (degree 1), trace its branch segment up to a junction or another leaf
        leaves = [u for u in alive if degrees[u] <= 1]
        if not leaves:
            break

        branch_segments = []
        for leaf in leaves:
            segment = [leaf]
            curr = leaf
            prev = -1
            while True:
                nbrs = [v for v in adj[curr] if v in alive and v != prev]
                if len(nbrs) == 1:
                    next_node = nbrs[0]
                    deg_next = degrees[next_node]
                    if deg_next >= 3:
                        # Reached a branch junction
                        branch_segments.append((segment, next_node))
                        break
                    elif deg_next <= 1:
                        # Reached opposite leaf of a disconnected segment
                        break
                    else:
                        segment.append(next_node)
                        prev = curr
                        curr = next_node
                else:
                    break

        if not branch_segments:
            # Fallback if cycles exist and no degree 1 endpoints
            break

        # Group segments reaching the same junction
        junction_map: Dict[int, List[List[int]]] = {}
        for seg, junc in branch_segments:
            junction_map.setdefault(junc, []).append(seg)

        pruned_any = False
        for junc, segs in junction_map.items():
            if len(segs) > 1:
                # Multiple branches meet at this junction: prune the shortest branch(es)
                segs.sort(key=lambda s: len(s))
                # Prune the shortest segment
                shortest_seg = segs[0]
                for node in shortest_seg:
                    alive.remove(node)
                pruned_any = True
            elif len(segs) == 1 and len(degrees) > len(segs[0]) + 2:
                # Single branch meeting a multi-way junction: if it's shorter than the remaining body
                seg = segs[0]
                if len(seg) < len(alive) / 2:
                    for node in seg:
                        alive.remove(node)
                    pruned_any = True

        if not pruned_any:
            # If no branch could be selectively pruned, prune the absolute shortest terminal branch
            branch_segments.sort(key=lambda s: len(s[0]))
            for node in branch_segments[0][0]:
                alive.remove(node)

    # In case alive became too small, fallback to largest connected component
    if len(alive) < 2:
        alive = set(range(num_pts))

    # Form final unbranched spine mask
    main_spine_mask = np.zeros_like(raw_skel, dtype=bool)
    for i in alive:
        r, c = skel_pts[i]
        main_spine_mask[r, c] = True

    # Identify final endpoints
    final_degrees = {u: len(adj[u] & alive) for u in alive}
    end_indices = [u for u in alive if final_degrees[u] <= 1]
    if len(end_indices) >= 2:
        end_pts = [tuple(skel_pts[end_indices[0]]), tuple(skel_pts[end_indices[-1]])]
    elif len(end_indices) == 1:
        end_pts = [tuple(skel_pts[end_indices[0]])]
    else:
        end_pts = [tuple(skel_pts[i]) for i in list(alive)[:2]]

    spine_coords = [tuple(skel_pts[i]) for i in alive]

    return {
        "raw_skeleton": raw_skel,
        "main_spine": main_spine_mask,
        "endpoints": end_pts,
        "branch_points": branch_pts,
        "spine_coords": spine_coords,
    }


def get_niter(dists: np.ndarray) -> int:
    """
    Computes number of Eikonal iterations empirically found to be the lower bound
    for convergence, exactly following Omnipose (omnipose.core.get_niter):
        niter = ceil(max(dists) * 1.16) + 1
    where dists is computed from a classical Euclidean distance transform (EDT).
    """
    max_d = float(np.max(dists)) if np.any(dists) else 0.0
    return int(np.ceil(max_d * 1.16)) + 1


def solve_eikonal_fast_sweeping(
    domain_mask: np.ndarray,
    source_mask: np.ndarray,
    num_sweeps: Optional[int] = None,
    h: float = 1.0,
    smooth: bool = False,
    smoothing_factor: float = 0.25,
) -> np.ndarray:
    """
    Solves the continuous Eikonal equation:
        ||grad T|| = 1 / f(x) = 1,
        with T = 0 on source_mask,
    strictly within domain_mask, propagating outward from source_mask to domain_mask boundaries.

    Incorporates Omnipose-style relaxation and convergence dynamics:
    - If num_sweeps is None, determines the required iteration count dynamically using
      a classical distance transform (get_niter(edt(domain_mask))).
    - If smooth is True, applies local box/Laplacian convolution after every sweep to smooth
      the distance field (and thereby the resulting flow field) without decaying into zero-gradient dead zones.

    Args:
        domain_mask: 2D boolean array [H, W] indicating valid domain (foreground instance).
        source_mask: 2D boolean array [H, W] indicating zero-level set boundary condition (main spine).
        num_sweeps: Optional sweep count. If None, dynamically computed via classical DT.
        h: Grid spacing (default: 1.0).
        smooth: If True, applies iterative neighborhood smoothing after every iteration.
        smoothing_factor: Weight of smoothing relaxation when smooth=True (default: 0.25).

    Returns:
        dist: 2D float32 array [H, W] of distances from source_mask inside domain_mask.
              Outside domain_mask, values remain 0.0.
    """
    H, W = domain_mask.shape
    INF = 1e9

    if not np.any(domain_mask):
        return np.zeros((H, W), dtype=np.float32)

    # 1. Determine number of iterations using classical distance transform (Omnipose method)
    if num_sweeps is None:
        classical_edt = ndi.distance_transform_edt(domain_mask)
        # Omnipose formula: ceil(max(dists)*1.16) + 1
        # For sweeping with 4 directions, each sweep covers 1 pass in that quadrant.
        # We ensure at least 4 sweeps (one in each direction) and scale by the classical DT depth.
        est_iters = get_niter(classical_edt)
        num_sweeps = max(4, min(est_iters, 40))

    # Initialize distance array
    T = np.full((H, W), INF, dtype=np.float64)
    active_source = source_mask & domain_mask
    if not np.any(active_source):
        y_c, x_c = np.where(domain_mask)
        if len(y_c) > 0:
            active_source[int(np.mean(y_c)), int(np.mean(x_c))] = True

    T[active_source] = 0.0

    # Fast Sweeping 4 diagonal quadrants:
    sweep_directions = [
        (range(0, H), range(0, W)),
        (range(H - 1, -1, -1), range(0, W)),
        (range(0, H), range(W - 1, -1, -1)),
        (range(H - 1, -1, -1), range(W - 1, -1, -1)),
    ]

    h_sq = h * h

    for sweep in range(num_sweeps):
        r_range, c_range = sweep_directions[sweep % 4]
        for r in r_range:
            for c in c_range:
                if not domain_mask[r, c] or active_source[r, c]:
                    continue

                Tx = INF
                if c > 0 and domain_mask[r, c - 1]:
                    Tx = min(Tx, T[r, c - 1])
                if c < W - 1 and domain_mask[r, c + 1]:
                    Tx = min(Tx, T[r, c + 1])

                Ty = INF
                if r > 0 and domain_mask[r - 1, c]:
                    Ty = min(Ty, T[r - 1, c])
                if r < H - 1 and domain_mask[r + 1, c]:
                    Ty = min(Ty, T[r + 1, c])

                # Solve quadratic: (T - Tx)^2 + (T - Ty)^2 = h^2
                if abs(Tx - Ty) < h:
                    T_candidate = 0.5 * (Tx + Ty + np.sqrt(max(0.0, 2.0 * h_sq - (Tx - Ty) ** 2)))
                else:
                    T_candidate = min(Tx, Ty) + h

                if T_candidate < T[r, c]:
                    T[r, c] = T_candidate

        # Omnipose smooth flag: iterative smoothing after every sweep
        if smooth and smoothing_factor > 0.0:
            alpha = float(np.clip(smoothing_factor, 0.0, 0.8))
            valid_pts = domain_mask & (~active_source) & (T < INF / 2)
            if np.any(valid_pts):
                T_curr = T.copy()
                sum_neighbors = np.zeros_like(T)
                count_neighbors = np.zeros_like(T)

                for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                    shifted_T = np.roll(np.roll(T_curr, dr, axis=0), dc, axis=1)
                    shifted_valid = np.roll(np.roll(domain_mask, dr, axis=0), dc, axis=1) & (shifted_T < INF / 2)
                    sum_neighbors += np.where(shifted_valid, shifted_T, 0.0)
                    count_neighbors += shifted_valid.astype(np.float64)

                has_neighbors = valid_pts & (count_neighbors > 0)
                avg_neighbors = np.zeros_like(T)
                avg_neighbors[has_neighbors] = sum_neighbors[has_neighbors] / count_neighbors[has_neighbors]

                # Blend updated values with local mean
                T[has_neighbors] = (1.0 - alpha) * T[has_neighbors] + alpha * avg_neighbors[has_neighbors]
                # Keep source boundary condition pinned to 0
                T[active_source] = 0.0

    # Unreached domain points fallback
    unreached = domain_mask & (T >= INF / 2)
    if np.any(unreached):
        edt_fallback = ndi.distance_transform_edt(~active_source)
        T[unreached] = edt_fallback[unreached]

    # Mask outside domain to 0.0
    T[~domain_mask] = 0.0
    return T.astype(np.float32)

    # Mask outside domain to 0.0
    T[~domain_mask] = 0.0
    return T.astype(np.float32)


def compute_domain_aware_gradient(
    distance: np.ndarray,
    domain_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Computes exact, artifact-free internal gradients of the distance field strictly within domain_mask.
    
    Standard central finite differences `np.gradient(distance)` across the boundary jump
    between interior distance (e.g. 15.0 px) and exterior background (0.0 px), causing catastrophic
    boundary artifacts (vectors pointing inward toward 0 or erratic diagonal directions).
    
    This function uses one-sided forward/backward differences strictly anchored within domain_mask,
    ensuring outward vector flow remains smooth, continuous, and directed exactly toward the boundary.
    """
    H, W = distance.shape
    grad_y = np.zeros((H, W), dtype=np.float32)
    grad_x = np.zeros((H, W), dtype=np.float32)

    # Horizontal gradient (x / columns)
    has_left = np.zeros((H, W), dtype=bool)
    has_right = np.zeros((H, W), dtype=bool)
    has_left[:, 1:] = domain_mask[:, :-1]
    has_right[:, :-1] = domain_mask[:, 1:]

    # Case 1: Both left and right neighbors are in domain -> Central difference
    both_x = domain_mask & has_left & has_right
    grad_x[both_x] = 0.5 * (distance[:, 2:][both_x[:, 1:-1]] - distance[:, :-2][both_x[:, 1:-1]])

    # Case 2: Only left neighbor in domain (right boundary) -> Backward difference
    left_only = domain_mask & has_left & (~has_right)
    grad_x[left_only] = distance[left_only] - distance[:, :-1][left_only[:, 1:]]

    # Case 3: Only right neighbor in domain (left boundary) -> Forward difference
    right_only = domain_mask & (~has_left) & has_right
    grad_x[right_only] = distance[:, 1:][right_only[:, :-1]] - distance[right_only]

    # Vertical gradient (y / rows)
    has_up = np.zeros((H, W), dtype=bool)
    has_down = np.zeros((H, W), dtype=bool)
    has_up[1:, :] = domain_mask[:-1, :]
    has_down[:-1, :] = domain_mask[1:, :]

    # Case 1: Both up and down neighbors are in domain -> Central difference
    both_y = domain_mask & has_up & has_down
    grad_y[both_y] = 0.5 * (distance[2:, :][both_y[1:-1, :]] - distance[:-2, :][both_y[1:-1, :]])

    # Case 2: Only up neighbor in domain (bottom boundary) -> Backward difference
    up_only = domain_mask & has_up & (~has_down)
    grad_y[up_only] = distance[up_only] - distance[:-1, :][up_only[1:, :]]

    # Case 3: Only down neighbor in domain (top boundary) -> Forward difference
    down_only = domain_mask & (~has_up) & has_down
    grad_y[down_only] = distance[1:, :][down_only[:-1, :]] - distance[down_only]

    return grad_y, grad_x


def compute_instance_skeleton_eikonal(
    instance_mask: np.ndarray,
    inst_id: int,
    num_sweeps: Optional[int] = None,
    crop_padding: int = 2,
    smooth: bool = True,
    smoothing_factor: float = 0.25,
) -> Dict[str, Any]:
    """
    Computes the main medial skeleton and Eikonal distance field for a single instance.
    Runs in cropped bounding box coordinate space for computational efficiency.

    Args:
        instance_mask: 2D integer array [H, W] of instance IDs.
        inst_id: The specific instance ID to process.
        num_sweeps: Sweeps for Fast Sweeping Eikonal solver. If None, dynamically determined
                    from classical distance transform (EDT) exactly like Omnipose.
        crop_padding: Bounding box padding.
        smooth: If True, applies iterative neighborhood smoothing after every iteration.
        smoothing_factor: Weight of smoothing relaxation (default: 0.25).

    Returns:
        dict:
            - "bbox": (ymin, ymax, xmin, xmax) in full image coordinates.
            - "sub_mask": Cropped boolean mask of this instance.
            - "raw_skeleton": Cropped boolean mask of full skeleton with branches.
            - "main_spine": Cropped boolean mask of main medial skeleton spine.
            - "distance": Cropped float32 distance field (0 on spine -> max at boundary).
            - "flow_x": Cropped float32 unit outward flow in x.
            - "flow_y": Cropped float32 unit outward flow in y.
            - "endpoints": Endpoints of spine in cropped space.
            - "branch_points": Branch points in cropped space.
    """
    binary = (instance_mask == inst_id)
    if not np.any(binary):
        H, W = instance_mask.shape
        empty = np.zeros((H, W), dtype=bool)
        return {
            "bbox": (0, H, 0, W),
            "sub_mask": empty,
            "raw_skeleton": empty,
            "main_spine": empty,
            "distance": np.zeros((H, W), dtype=np.float32),
            "flow_x": np.zeros((H, W), dtype=np.float32),
            "flow_y": np.zeros((H, W), dtype=np.float32),
            "endpoints": [],
            "branch_points": [],
        }

    y_idx, x_idx = np.where(binary)
    H, W = instance_mask.shape
    ymin = max(0, int(y_idx.min()) - crop_padding)
    ymax = min(H, int(y_idx.max()) + 1 + crop_padding)
    xmin = max(0, int(x_idx.min()) - crop_padding)
    xmax = min(W, int(x_idx.max()) + 1 + crop_padding)

    sub_mask = binary[ymin:ymax, xmin:xmax]

    # 1. Main medial skeleton extraction via graph pruning
    skel_res = extract_main_medial_skeleton(sub_mask)
    raw_skel = skel_res["raw_skeleton"]
    main_spine = skel_res["main_spine"]

    # 2. Solve Eikonal equation from main_spine outward within sub_mask
    sub_dist = solve_eikonal_fast_sweeping(
        domain_mask=sub_mask,
        source_mask=main_spine,
        num_sweeps=num_sweeps,
        smooth=smooth,
        smoothing_factor=smoothing_factor,
    )

    # 3. Compute domain-aware one-sided gradients inside sub_mask (eliminates boundary step noise)
    gy, gx = compute_domain_aware_gradient(sub_dist, sub_mask)
    gnorm = np.sqrt(gx**2 + gy**2) + 1e-8
    flow_x = np.where(sub_mask, gx / gnorm, 0.0).astype(np.float32)
    flow_y = np.where(sub_mask, gy / gnorm, 0.0).astype(np.float32)

    return {
        "bbox": (ymin, ymax, xmin, xmax),
        "sub_mask": sub_mask,
        "raw_skeleton": raw_skel,
        "main_spine": main_spine,
        "distance": sub_dist,
        "flow_x": flow_x,
        "flow_y": flow_y,
        "endpoints": skel_res["endpoints"],
        "branch_points": skel_res["branch_points"],
        "spine_coords": skel_res["spine_coords"],
    }


def compute_skeleton_eikonal_distance_field(
    instance_mask: np.ndarray,
    num_sweeps: Optional[int] = None,
    smooth: bool = True,
    smoothing_factor: float = 0.25,
) -> Dict[str, Any]:
    """
    Computes the full canvas distance field from main medial skeletons to boundaries
    for all instances in an image.

    Args:
        instance_mask: 2D integer array [H, W] of labeled instances (0 = bg, 1..N = instances).
        num_sweeps: Sweeps per instance. If None, dynamically determined via classical DT.
        smooth: If True, applies iterative neighborhood smoothing after every iteration.
        smoothing_factor: Weight of smoothing relaxation (default: 0.25).

    Returns:
        dict:
            - "distance": Full canvas float32 array [H, W] (0 on spine -> boundary).
            - "flow_x": Full canvas float32 array [H, W] unit flow x.
            - "flow_y": Full canvas float32 array [H, W] unit flow y.
            - "raw_skeleton": Full canvas boolean array [H, W] (all skeletons with branches).
            - "main_spine": Full canvas boolean array [H, W] (only unbranched spines).
            - "instance_details": Dict mapping inst_id -> single instance computation dict.
    """
    labels = np.asarray(instance_mask)
    H, W = labels.shape
    unique_ids = np.unique(labels)
    unique_ids = unique_ids[unique_ids > 0]

    full_dist = np.zeros((H, W), dtype=np.float32)
    full_flow_x = np.zeros((H, W), dtype=np.float32)
    full_flow_y = np.zeros((H, W), dtype=np.float32)
    full_raw_skel = np.zeros((H, W), dtype=bool)
    full_main_spine = np.zeros((H, W), dtype=bool)
    instance_details: Dict[int, Dict[str, Any]] = {}

    for inst_id in unique_ids:
        inst_res = compute_instance_skeleton_eikonal(
            instance_mask=labels,
            inst_id=int(inst_id),
            num_sweeps=num_sweeps,
            smooth=smooth,
            smoothing_factor=smoothing_factor,
        )
        ymin, ymax, xmin, xmax = inst_res["bbox"]
        sub_mask = inst_res["sub_mask"]

        full_dist[ymin:ymax, xmin:xmax][sub_mask] = inst_res["distance"][sub_mask]
        full_flow_x[ymin:ymax, xmin:xmax][sub_mask] = inst_res["flow_x"][sub_mask]
        full_flow_y[ymin:ymax, xmin:xmax][sub_mask] = inst_res["flow_y"][sub_mask]
        full_raw_skel[ymin:ymax, xmin:xmax][inst_res["raw_skeleton"]] = True
        full_main_spine[ymin:ymax, xmin:xmax][inst_res["main_spine"]] = True
        instance_details[int(inst_id)] = inst_res

    return {
        "distance": full_dist,
        "flow_x": full_flow_x,
        "flow_y": full_flow_y,
        "raw_skeleton": full_raw_skel,
        "main_spine": full_main_spine,
        "instance_details": instance_details,
    }
