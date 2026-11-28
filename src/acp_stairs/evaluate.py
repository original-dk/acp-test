import json
from pathlib import Path
import mujoco
import numpy as np
import torch

from .env import TrackerEnv
from .ppo import Agent
from .scene import ROOT


def evaluate(checkpoint, episodes=5, video=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = TrackerEnv(saved["motion"], seed=123)
    if saved["scene_sha256"] != env.clip["metadata"]["scene_sha256"]:
        raise ValueError("Checkpoint and scene mismatch")
    agent = Agent(saved["actor_dim"], saved["critic_dim"], saved["config"])
    agent.load_state_dict(saved["agent"]); agent.eval()
    torch.set_num_threads(2)
    renderer = None; writer = None
    if video:
        import imageio.v2 as imageio
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(env.model, height=480, width=640)
        writer = imageio.get_writer(video, fps=25)
    results = []
    try:
        for episode in range(episodes):
            state = env.reset(phase=0.)
            total = 0.; errors = []
            for step in range(len(env.clip["qpos"])-1):
                with torch.no_grad():
                    action = agent.actor(torch.from_numpy(state[0])).numpy()
                state, reward, done, info = env.step(action)
                total += reward; errors.append(info["base_error_m"])
                if renderer is not None and episode == 0 and step % 2 == 0:
                    camera = mujoco.MjvCamera()
                    camera.lookat[:] = env.data.qpos[:3]
                    camera.distance = 3.2; camera.azimuth = 135; camera.elevation = -20
                    renderer.update_scene(env.data, camera=camera)
                    writer.append_data(renderer.render())
                if done: break
            results.append(dict(success=info.get("success", False), steps=step+1,
                                reward=total, mean_base_error_m=float(np.mean(errors)),
                                final_base_position=env.data.qpos[:3].tolist()))
    finally:
        if writer is not None: writer.close()
        if renderer is not None: renderer.close()
    report = dict(synthetic=env.clip["metadata"]["synthetic"], evaluation_phase=0,
                  deterministic=True, episodes=results,
                  success_rate=float(np.mean([r["success"] for r in results])),
                  note="Synthetic standing success is not stair-climbing success. Deterministic fixed-scene episodes repeat the same conditions.")
    out = Path(checkpoint).parent / "evaluation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def preview_reference(motion, video=None):
    env = TrackerEnv(motion)
    if not video:
        import time
        from mujoco import viewer as mjviewer
        with mjviewer.launch_passive(env.model, env.data) as viewer:
            for q in env.clip["qpos"]:
                if not viewer.is_running(): break
                env.data.qpos[:] = q; mujoco.mj_forward(env.model, env.data)
                viewer.sync(); time.sleep(.02)
        return
    import imageio.v2 as imageio
    Path(video).parent.mkdir(parents=True, exist_ok=True)
    with mujoco.Renderer(env.model, height=480, width=640) as renderer, imageio.get_writer(video, fps=25) as writer:
        for q in env.clip["qpos"][::2]:
            env.data.qpos[:] = q; mujoco.mj_forward(env.model, env.data)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = env.data.qpos[:3]+np.array([.6, 0, 0])
            camera.distance = 3.5; camera.azimuth = 135; camera.elevation = -20
            renderer.update_scene(env.data, camera=camera)
            writer.append_data(renderer.render())
