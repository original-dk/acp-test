"""Play the original 29-joint CSV kinematically with aligned stair geometry."""
from pathlib import Path
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .scene import load_model, settings


def read_csv(path, yaw=180.):
    motion = np.loadtxt(path, delimiter=",", ndmin=2)
    if motion.shape[1] != 36 or not np.isfinite(motion).all():
        raise ValueError("Expected 36 finite columns: xyz[3], xyzw[4], G1 joints[29]")
    norms = np.linalg.norm(motion[:, 3:7], axis=1)
    if np.any(norms < 1e-8):
        raise ValueError("Zero root quaternion")
    qpos = motion.copy()
    turn = Rotation.from_euler("z", yaw, degrees=True)
    qpos[:, :3] = turn.apply(motion[:, :3])
    qpos[:, 3:7] = (turn * Rotation.from_quat(motion[:, 3:7])).as_quat(scalar_first=True)
    # Preserve all 29 joint angles from the supplied playback format.
    return qpos


def camera_for(model):
    camera = mujoco.MjvCamera()
    stairs = settings()["stairs"]
    camera.lookat[:] = [stairs["start_x"]*.8, 0, .65]
    camera.distance = 4.3
    camera.azimuth = 100
    camera.elevation = -18
    return camera


def play_csv(path, fps=30., loop=False, video=None, headless=False, yaw=180.):
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be finite and positive")
    model = load_model(); data = mujoco.MjData(model)
    qpos = read_csv(path, yaw=yaw)
    if model.nq != qpos.shape[1] or model.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE:
        raise ValueError("Expected floating-base G1 29-DoF model in CSV joint order")
    print(f"Playing {Path(path).name}: {len(qpos)} frames, {fps:g} FPS, yaw {yaw:g}deg; kinematic reference, not policy control", flush=True)
    if video:
        import imageio.v2 as imageio
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        model.vis.global_.offwidth = 1280
        model.vis.global_.offheight = 720
        with mujoco.Renderer(model, height=720, width=1280) as renderer, imageio.get_writer(video, fps=fps) as writer:
            camera = camera_for(model)
            for i, q in enumerate(qpos):
                data.qpos[:] = q; data.time = i/fps
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                writer.append_data(renderer.render())
        print(f"Video saved: {video}", flush=True)
        return
    if headless:
        for i, q in enumerate(qpos):
            data.qpos[:] = q; data.time = i/fps
            mujoco.mj_forward(model, data)
        print("All frames validated.", flush=True)
        return
    from mujoco import viewer as mjviewer
    data.qpos[:] = qpos[0]; mujoco.mj_forward(model, data)
    paused = [False]
    def key_callback(key):
        if key == 32:
            paused[0] = not paused[0]
    with mjviewer.launch_passive(model, data, key_callback=key_callback) as viewer:
        with viewer.lock():
            camera = camera_for(model)
            viewer.cam.lookat[:] = camera.lookat
            viewer.cam.distance = camera.distance
            viewer.cam.azimuth = camera.azimuth
            viewer.cam.elevation = camera.elevation
        while viewer.is_running():
            for i, q in enumerate(qpos):
                if not viewer.is_running(): return
                while paused[0] and viewer.is_running():
                    viewer.sync(); time.sleep(.02)
                start = time.perf_counter()
                with viewer.lock():
                    data.qpos[:] = q; data.time = i/fps
                    mujoco.mj_forward(model, data)
                viewer.sync()
                time.sleep(max(0., 1/fps - (time.perf_counter()-start)))
            if not loop:
                break
