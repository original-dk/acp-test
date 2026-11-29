"""Prepare 50 Hz ACP reference from the user's G1 CSV, without copying external data."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial.transform import Rotation, Slerp

from .csvplay import read_csv
from .motion import geom_owners, geometric_contacts, upcoming_targets
from .scene import ROOT, body_ids, settings


def digest(path):
    content = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def matches_reference_digest(path, expected):
    content = Path(path).read_bytes()
    lf = content.replace(b"\r\n", b"\n")
    # Existing references may store the raw Windows checkout hash.
    return any(hashlib.sha256(candidate).hexdigest() == expected
               for candidate in (lf, content, lf.replace(b"\n", b"\r\n")))


def lift_penetrating_feet(model, data, qpos, owners):
    """Raise the root smoothly where a foot penetrates a walkable surface."""
    lift = np.zeros(len(qpos))
    for i, pose in enumerate(qpos):
        data.qpos[:] = pose
        mujoco.mj_forward(model, data)
        for contact in data.contact:
            terrain, foot = map(int, contact.geom)
            normal_z = contact.frame[2]
            if model.geom_bodyid[foot] == 0:
                terrain, foot = foot, terrain
                normal_z = -normal_z
            if model.geom_bodyid[terrain] == 0 and owners[foot] in (0, 1) and normal_z > .99:
                lift[i] = max(lift[i], -contact.dist / normal_z)
    # The local maximum keeps the smoothed correction above each frame's required lift.
    lift = uniform_filter1d(maximum_filter1d(lift, size=9, mode="nearest"), size=9, mode="nearest")
    qpos[:, 2] += lift
    return float(lift.max())


def prepare(config, output=None):
    if not np.isfinite(config["source_fps"]) or config["source_fps"] <= 0:
        raise ValueError("source_fps must be finite and positive")
    foot_tolerance = config.get("foot_contact_tolerance")
    if foot_tolerance is not None and (not np.isfinite(foot_tolerance) or foot_tolerance < 0):
        raise ValueError("foot_contact_tolerance must be finite and nonnegative")
    asset = Path(config["asset_path"]).resolve()
    source = Path(config["motion_path"])
    if not source.is_absolute(): source = ROOT / source
    q = read_csv(source, config["motion_yaw"])
    tree = ET.parse(asset); root = tree.getroot()
    root.find("compiler").set("meshdir", asset.parent.as_posix())
    world = root.find("worldbody")
    ET.SubElement(world, "geom", name="floor", type="plane", size="20 20 .1")
    stairs = settings()["stairs"]
    for i in range(stairs["count"]):
        depth = stairs["run"] + (stairs["landing"] if i == stairs["count"]-1 else 0)
        h = (i+1)*stairs["rise"]
        x = stairs["start_x"]+i*stairs["run"]+depth/2
        ET.SubElement(world, "geom", name=f"stair_{i}", type="box",
                      pos=f"{x} 0 {h/2}", size=f"{depth/2} {stairs['width']/2} {h/2}")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    joint_names = [model.joint(i).name for i in range(1, model.njnt)]
    if len(joint_names) != 29 or model.nq != 36:
        raise ValueError("Expected G1 29-joint source model")
    active = [i for i, name in enumerate(joint_names) if "wrist" not in name]
    wrists = [i for i, name in enumerate(joint_names) if "wrist" in name]
    q[:, np.asarray(wrists)+7] = 0.
    tsource = np.arange(len(q))/config["source_fps"]
    times = np.arange(0., tsource[-1]+1e-8, .02)
    times = np.minimum(times, tsource[-1])
    resampled = np.column_stack([np.interp(times, tsource, q[:, i]) for i in range(36)])
    resampled[:, 3:7] = Slerp(tsource, Rotation.from_quat(q[:, 3:7], scalar_first=True))(times).as_quat(scalar_first=True)
    # One constant vertical alignment from first-frame foot collision geometry to floor.
    data.qpos[:] = resampled[0]; mujoco.mj_forward(model, data)
    owners = geom_owners(model)
    sole_distances = [mujoco.mj_geomDistance(model, data, int(g), model.geom("floor").id, 1., None)
                      for g in np.flatnonzero(np.isin(owners, [0, 1]))]
    zoffset = -min(sole_distances)
    resampled[:, 2] += zoffset
    foot_lift = lift_penetrating_feet(model, data, resampled, owners)
    qvel = np.zeros((len(times), model.nv))
    for t in range(len(times)-1):
        mujoco.mj_differentiatePos(model, qvel[t], .02, resampled[t], resampled[t+1])
    qvel[-1] = qvel[-2]
    bodies, flags, points, minimum = [], [], [], []
    for qpos, velocity in zip(resampled, qvel):
        data.qpos[:], data.qvel[:] = qpos, velocity
        mujoco.mj_forward(model, data)
        f, p, distance = geometric_contacts(model, data, config["contact_tolerance"], True,
                                             foot_tolerance=foot_tolerance)
        bodies.append(data.xpos[body_ids(model)].copy())
        flags.append(f); points.append(p); minimum.append(distance)
    flags, points = np.asarray(flags), np.asarray(points)
    targets, valid = upcoming_targets(flags, points, .02)
    penetration = float(max(0., -min(minimum)))
    metadata = dict(source=str(source.resolve()), source_sha256=digest(source),
                    asset_path=str(asset), asset_sha256=digest(asset), stairs=stairs,
                    source_fps=config["source_fps"], fps=50, synthetic=False,
                    yaw_degrees=config["motion_yaw"], zoffset_m=zoffset, max_foot_lift_m=foot_lift,
                    joint_names=joint_names, active_indices=active, wrist_indices=wrists,
                    label_method="MuJoCo signed geometry proximity, not contact forces",
                    max_penetration_m=penetration, body_names=list(settings()["bodies"]))
    if foot_tolerance is not None:
        metadata["foot_contact_tolerance"] = foot_tolerance
    output = Path(output) if output is not None else ROOT / "data/processed/genesis_stairs.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, qpos=resampled, qvel=qvel, body_positions=bodies,
                        contact_flags=flags, contact_positions=points, contact_targets=targets,
                        target_valid=valid, min_geometry_distance=minimum, metadata=json.dumps(metadata))
    summary = dict(metadata, frames=len(times), duration_s=float(times[-1]),
                   contact_frames=flags.sum(axis=0).tolist(), output=str(output))
    report = ROOT / "output/genesis_reference_report.json"
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    if penetration > config["max_reference_penetration"]:
        raise ValueError(f"Reference penetrates terrain by {penetration:.3f}m. Repair alignment before training.")
    return output
