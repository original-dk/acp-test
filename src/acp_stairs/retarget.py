"""Experimental bounded landmark IK; not the authors' contact-aware retargeter."""
from pathlib import Path
import mujoco
import numpy as np
from scipy.optimize import least_squares

from .bvh import read_bvh
from .motion import pack
from .scene import body_ids, default_qpos, indices, load_model

ALIASES = {
    "left_foot": "LeftFoot", "right_foot": "RightFoot",
    "left_knee": "LeftLeg", "right_knee": "RightLeg",
    "left_hand": "LeftHand", "right_hand": "RightHand",
    "left_elbow": "LeftForeArm", "right_elbow": "RightForeArm", "pelvis": "Hips",
}


def retarget_bvh(path, output, scale=.01, yaw=0., offset=(0., 0., 0.)):
    nodes, human, source_dt = read_bvh(Path(path))
    names = [n["name"].split(":")[-1].removeprefix("mixamorig") for n in nodes]
    missing = set(ALIASES.values()) - set(names)
    if missing:
        raise ValueError(f"BVH landmarks missing: {sorted(missing)}; got {names}")
    human = human[:, [names.index(v) for v in ALIASES.values()]]
    # Source Y-up -> robot Z-up, source +Z -> robot +X, proper rotation.
    human = human[:, :, [2, 0, 1]] * scale
    c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
    human = human @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    model = load_model(); data = mujoco.MjData(model)
    qa, _ = indices(model); ids = body_ids(model)
    default = default_qpos(model)
    human -= np.r_[human[0, -1, :2], 0]
    # Initial pelvis height alignment is explicit; environment alignment still needs visual QA.
    human[:, :, 2] += default[2] - human[0, -1, 2]
    human += np.array(offset)
    times = np.arange(0, (len(human)-1)*source_dt, .02)
    samples = np.empty((len(times), 9, 3))
    for b in range(9):
        for axis in range(3):
            samples[:, b, axis] = np.interp(times, np.arange(len(human))*source_dt, human[:, b, axis])
    x = np.r_[default[:3], np.deg2rad(yaw), default[qa]]
    bounds = model.jnt_range[model.actuator_trnid[:, 0]]
    lower = np.r_[[-np.inf]*4, bounds[:, 0]]
    upper = np.r_[[np.inf]*4, bounds[:, 1]]
    qposes, errors = [], []
    weights = np.array([2, 2, 1, 1, 1, 1, 1, 1, 2])[:, None]
    for frame, target in enumerate(samples):
        previous = x.copy()

        def assign(v):
            data.qpos[:] = default
            data.qpos[:3] = v[:3]
            data.qpos[3:7] = [np.cos(v[3]/2), 0, 0, np.sin(v[3]/2)]
            data.qpos[qa] = v[4:]
            mujoco.mj_forward(model, data)

        def residual(v):
            assign(v)
            return np.r_[((data.xpos[ids]-target)*weights).ravel(), .08*(v-previous)]

        result = least_squares(residual, np.clip(x, lower+1e-7, upper-1e-7),
                               bounds=(lower, upper), max_nfev=60, ftol=1e-5)
        x = result.x; assign(x)
        qposes.append(data.qpos.copy())
        errors.append(float(np.mean(np.linalg.norm(data.xpos[ids]-target, axis=1))))
        if frame % 50 == 0:
            print(f"IK {frame}/{len(samples)} landmark error {errors[-1]:.3f}m", flush=True)
    meta = pack(qposes, 50, output, str(path))
    return dict(**meta, mean_landmark_error_m=float(np.mean(errors)),
                warning="Experimental position IK; no obstacle-distance constraints. Inspect penetration before training.")
