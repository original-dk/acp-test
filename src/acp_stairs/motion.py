"""Motion IO, geometric labels, and a deliberately synthetic pipeline fixture."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import median_filter

from .scene import ROOT, body_ids, default_qpos, indices, load_model, scan, settings


def scene_hash():
    return hashlib.sha256((ROOT / "output/scene.xml").read_bytes()).hexdigest()


def geom_owners(model):
    ids = body_ids(model)
    owners = np.full(model.ngeom, -1, dtype=int)
    for g in range(model.ngeom):
        if not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        b = int(model.geom_bodyid[g])
        while b:
            if b in ids:
                owners[g] = int(np.flatnonzero(ids == b)[0])
                break
            b = int(model.body_parentid[b])
    return owners


def geometric_contacts(model, data, tolerance=.015, include_min_distance=False, *, foot_tolerance=None):
    """Proximity labels for kinematic reference frames, NOT physical force labels."""
    flags = np.zeros(9, dtype=bool)
    positions = np.zeros((9, 3))
    distances = np.full(9, np.inf)
    owners = geom_owners(model)
    min_distance = .1
    terrain = np.flatnonzero((model.geom_bodyid == 0) & (model.geom_contype != 0))
    for g in np.flatnonzero(owners >= 0):
        for h in terrain:
            segment = np.zeros(6)
            d = mujoco.mj_geomDistance(model, data, int(g), int(h), .1, segment)
            min_distance = min(min_distance, d)
            b = owners[g]
            threshold = foot_tolerance if foot_tolerance is not None and b in (0, 1) else tolerance
            if d <= threshold and d < distances[b]:
                flags[b], distances[b] = True, d
                positions[b] = segment[3:]
    if include_min_distance:
        return flags, positions, min_distance
    return flags, positions


def measured_contacts(model, data):
    owners = geom_owners(model)
    vertical = np.zeros(9)
    force = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        g1, g2 = int(c.geom1), int(c.geom2)
        if model.geom_bodyid[g1] == 0:
            owner = owners[g2]
        elif model.geom_bodyid[g2] == 0:
            owner = owners[g1]
        else:
            continue  # Exclude robot self-contact.
        if owner < 0:
            continue
        mujoco.mj_contactForce(model, data, i, force)
        vertical[owner] += abs((c.frame.reshape(3, 3).T @ force[:3])[2])
    return vertical > 1.


def upcoming_targets(flags, positions, dt, horizon=1.5):
    targets = np.zeros_like(positions)
    valid = np.zeros_like(flags)
    for b in range(9):
        next_index = None
        for t in range(len(flags)-1, -1, -1):
            if flags[t, b]:
                next_index = t
            if next_index is not None and (next_index-t)*dt <= horizon:
                targets[t, b] = positions[next_index, b]
                valid[t, b] = True
    return targets, valid


def pack(qpos, fps, path, source, synthetic=False):
    model = load_model()
    qpos = np.asarray(qpos, dtype=np.float64)
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or len(qpos) < 3:
        raise ValueError(f"qpos must have shape (T>=3, {model.nq})")
    if not np.isfinite(qpos).all() or fps <= 0:
        raise ValueError("Nonfinite motion or invalid fps")
    norms = np.linalg.norm(qpos[:, 3:7], axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Zero root quaternion")
    qpos[:, 3:7] /= norms[:, None]
    dt = 1 / fps
    qvel = np.empty((len(qpos), model.nv))
    for t in range(len(qpos)-1):
        mujoco.mj_differentiatePos(model, qvel[t], dt, qpos[t], qpos[t+1])
    qvel[-1] = qvel[-2]
    data = mujoco.MjData(model)
    flags, points, bodies, scans, minimum_distances = [], [], [], [], []
    for q, v in zip(qpos, qvel):
        data.qpos[:], data.qvel[:] = q, v
        mujoco.mj_forward(model, data)
        f, p, distance = geometric_contacts(model, data, include_min_distance=True)
        minimum_distances.append(distance)
        flags.append(f); points.append(p)
        bodies.append(data.xpos[body_ids(model)].copy())
        scans.append(scan(model, data))
    flags, points = np.asarray(flags), np.asarray(points)
    # Drop isolated one-frame proximity flicker; does not imply dynamic feasibility.
    flags &= median_filter(flags.astype(np.uint8), size=(3, 1), mode="nearest").astype(bool)
    points[~flags] = 0
    targets, valid = upcoming_targets(flags, points, dt)
    meta = dict(source=str(source), synthetic=synthetic, scene_sha256=scene_hash(),
                body_names=list(settings()["bodies"]),
                joint_names=[model.joint(int(j)).name for j in model.actuator_trnid[:, 0]],
                label_method="MuJoCo signed geometry distance <= 0.015m; not contact forces",
                coordinate_frame="world; MuJoCo root quaternion wxyz", fps=fps)
    meta["max_geometry_penetration_m"] = float(max(0., -min(minimum_distances)))
    meta["penetration_qa_pass"] = meta["max_geometry_penetration_m"] <= .03
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, qpos=qpos, qvel=qvel, fps=fps, contact_flags=flags,
                        contact_positions=points, body_positions=bodies,
                        contact_targets=targets, target_valid=valid, terrain_scan=scans,
                        minimum_geometry_distance=minimum_distances,
                        metadata=json.dumps(meta))
    return meta


def load_clip(path):
    with np.load(path, allow_pickle=False) as z:
        clip = {k: z[k] for k in z.files}
    clip["metadata"] = json.loads(str(clip["metadata"]))
    if clip["metadata"]["scene_sha256"] != scene_hash():
        raise ValueError("Scene changed. Reprocess the reference before training.")
    if not np.isclose(float(clip["fps"]), 50):
        raise ValueError("Training requires a 50 Hz reference; resample before packing.")
    return clip


def fixture(path):
    """Standing fixture on the approach floor; never represents stair-climbing data."""
    model = load_model()
    q = default_qpos(model)
    data = mujoco.MjData(model)
    data.qpos[:] = q
    mujoco.mj_forward(model, data)
    # Align actual foot collision geometry with the floor.
    owners = geom_owners(model)
    bottoms = []
    for g in np.flatnonzero(np.isin(owners, [0, 1])):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            bottoms.append(data.geom_xpos[g, 2] - model.geom_size[g, 0])
    q[2] -= min(bottoms)
    return pack(np.tile(q, (151, 1)), 50, path, "synthetic standing smoke fixture", synthetic=True)
