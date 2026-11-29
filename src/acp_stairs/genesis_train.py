"""Batched PPO training and real Genesis rollout evaluation for ACP Stage 1."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import yaml

from .genesis_data import matches_reference_digest, prepare
from .genesis_env import GenesisTracker
from .scene import ROOT


def train(config, reference, resume=None):
    log_interval = config.get("log_interval", 50)
    if not isinstance(log_interval, int) or log_interval < 1:
        raise ValueError("log_interval must be a positive integer")
    for key in ("num_envs", "iterations", "rollout_steps", "epochs", "minibatches"):
        if config[key] < 1: raise ValueError(f"{key} must be positive")
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    env = GenesisTracker(config, reference)
    from .rsl_update import RslPPOUpdater
    updater = RslPPOUpdater(config, env.num_envs, env.device)
    iteration = 0; steps = 0
    if resume:
        saved = torch.load(resume, map_location=env.device, weights_only=False)
        for key, config_key in (("source_sha256", "motion_path"), ("asset_sha256", "asset_path")):
            if not matches_reference_digest(ROOT / config[config_key], saved["reference_metadata"][key]):
                raise ValueError(f"Resume reference mismatch: {key}")
        if saved["reference_metadata"] != env.meta:
            # Absolute root paths can differ after server migration; compare content and terrain.
            for key in ("stairs", "active_indices", "zoffset_m"):
                if saved["reference_metadata"][key] != env.meta[key]:
                    raise ValueError(f"Resume reference mismatch: {key}")
        if saved.get("training_semantics_version") != 4 or "rsl_rl" not in saved:
            raise ValueError("CSI and critic layout changed. Start a new training run; use diagnose.py to probe old checkpoints.")
        updater.algorithm.load(saved["rsl_rl"], load_cfg=None, strict=True)
        iteration = saved["iteration"]; steps = saved["steps"]
        restart_phase = config.get("restart_curriculum_phase")
        if restart_phase is None:
            env.phase = saved["curriculum_phase"]
            env.curriculum.phases.copy_(saved["curriculum_phases"].to(env.device))
            env.curriculum.best = env.curriculum.phases.min().item()
        else:
            if not 0 <= restart_phase <= .99:
                raise ValueError("restart_curriculum_phase must be in [0, 0.99]")
            env.phase = restart_phase
        torch.set_rng_state(saved["torch_rng"].cpu())
        random.setstate(saved["python_rng"]); np.random.set_state(saved["numpy_rng"])
        if env.device.type == "cuda" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
        env.reset(env.all_indices)
        print(f"Resumed update {iteration}, CSI phase {env.phase}; restarted ongoing episodes", flush=True)
    run = ROOT / "output/genesis_runs" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    manifest = dict(config=config, reference=str(Path(reference).resolve()), reference_metadata=env.meta,
                    genesis=env.gs.__version__, torch=torch.__version__, cuda=torch.version.cuda,
                    device=str(env.device), resume=str(resume) if resume else None,
                    algorithm="ACP Stage 1 PPO (RSL-RL 6.0.0)",
                    ppo_backend="rsl_rl",
                    rsl_rl_version="6.0.0",
                    training_semantics_version=4,
                    reward_log_units="weighted contribution per control step, including dt=0.02",
                    deviations=["Genesis instead of Isaac Lab", "readable-mimic PD and armature",
                                "six wrists held at zero by PD, 23 policy actions",
                                "analytic exact box height scan instead of LiDAR map",
                                "no domain randomization or observation noise",
                                "torque-limit loss uses explicit PD estimate before clamp",
                                "contact sensor ownership is closest-ancestor grouping"])
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "output/latest_genesis_run.txt").write_text(str(run), encoding="utf-8")
    def save(i, filename="checkpoint.pt"):
        payload = dict(rsl_rl=updater.algorithm.save(), config=config,
                       reference_metadata=env.meta, reference=str(Path(reference).resolve()),
                       iteration=i, steps=steps, curriculum_phase=env.phase,
                       curriculum_phases=env.curriculum.phases.clone(), training_semantics_version=4,
                       torch_rng=torch.get_rng_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if env.device.type == "cuda" else None)
        temporary = run / "checkpoint.tmp"
        torch.save(payload, temporary); temporary.replace(run / filename)
    print(f"Training output: {run}", flush=True)
    state = env.observations()
    from .diagnostics import FlightRecorder
    recorder = FlightRecorder(run, config)
    previous_reward = None
    clock = time.perf_counter()
    try:
        with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = None
            # iterations is the final iteration target when resuming.
            for i in range(iteration+1, config["iterations"]+1):
                start = time.perf_counter()
                rewards = []
                success, current_success, episode_returns, errors, frame_progress = [], [], [], [], []
                episode_steps, start_frames = [], []
                failures = {k: [] for k in ("position_failure", "rotation_failure", "height_failure", "numerical_failure")}
                rollout_phase = env.phase
                term_totals = {}
                action_diagnostics = dict(proposed_action_max=0., applied_action_max=0.,
                                          action_clip_fraction=0., observation_clip_fraction=0.)
                for rollout_step in range(config["rollout_steps"]):
                    before = (env.index.clone(), env.age.clone())
                    with torch.no_grad():
                        action = updater.act(state)
                    recorder.begin_step(i, rollout_step, env, state, action)
                    following, reward, done, info = env.step(action)
                    recorder.record(i, rollout_step, env, updater, state, action, following, reward, done, info, before)
                    if not torch.isfinite(following[0]).all() or not torch.isfinite(reward).all():
                        raise FloatingPointError("Nonfinite Genesis rollout")
                    updater.process_step(following, reward, done)
                    rewards.append(reward.detach())
                    state = following
                    success.extend(info["success"].tolist()); episode_returns.extend(info["episode_return"].tolist())
                    current_success.extend(info["success"][info["current_phase_episode"]].tolist())
                    episode_steps.extend(info["episode_steps"].tolist()); start_frames.extend(info["start_frame"].tolist())
                    for key in failures: failures[key].extend(info[key].tolist())
                    frame_progress.extend(info["completed_frames"].tolist())
                    errors.append(info["base_error_m"].mean().item())
                    for key, values in info["reward_terms"].items():
                        term_totals[key] = term_totals.get(key, 0.)+.02*values.mean().item()/config["rollout_steps"]
                    for key in action_diagnostics:
                        if key.endswith("_max"):
                            action_diagnostics[key] = max(action_diagnostics[key], info[key].max().item())
                        else:
                            action_diagnostics[key] += info[key].mean().item()/config["rollout_steps"]
                rollout_reward = torch.stack(rewards).mean().item()
                if action_diagnostics["proposed_action_max"] > config.get("diagnostic_action_threshold", 10.):
                    recorder.capture(i, "raw_action_threshold_before_update", updater, env)
                elif previous_reward is not None and rollout_reward < previous_reward-.08:
                    recorder.capture(i, "reward_drop_before_update", updater, env)
                losses = updater.update(state)
                previous_reward = rollout_reward
                recorder.flush()
                curriculum_report = env.advance_curriculum()
                steps += config["rollout_steps"]*env.num_envs
                if curriculum_report["curriculum_promoted"]:
                    save(i, f"curriculum_{i:06d}.pt")
                    print(f"CSI reached new minimum phase {curriculum_report['curriculum_phase_min']:.2f} at iteration {i}; saved checkpoint", flush=True)
                row = dict(iteration=i, steps=steps, mean_reward=torch.stack(rewards).mean().item(),
                           episodes=len(success), current_phase_episodes=len(current_success),
                           remaining_clip_success=float(np.mean(current_success)) if current_success else "",
                           all_episode_success=float(np.mean(success)) if success else "",
                           episode_return=float(np.mean(episode_returns)) if episode_returns else "",
                           mean_terminal_frame=float(np.mean(frame_progress)) if frame_progress else "",
                           mean_episode_steps=float(np.mean(episode_steps)) if episode_steps else "",
                           mean_start_frame=float(np.mean(start_frames)) if start_frames else "",
                           **{k+"_rate": float(np.mean(v)) if v else "" for k, v in failures.items()},
                           base_error_m=float(np.mean(errors)), rollout_phase=rollout_phase, curriculum_phase=env.phase,
                           **curriculum_report,
                           **action_diagnostics,
                           tracking_reward=sum(v for k, v in term_totals.items() if k.startswith(("base_", "joint_pos", "joint_vel", "contact_label", "contact_base", "contact_global"))),
                           penalty_reward=sum(v for k, v in term_totals.items() if not k.startswith(("base_", "joint_pos", "joint_vel", "contact_label", "contact_base", "contact_global"))),
                           seconds=time.perf_counter()-start, total_seconds=time.perf_counter()-clock,
                           **losses, **{f"reward_{k}": v for k, v in term_totals.items()})
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); file.flush()
                if i % log_interval == 0 or i == config["iterations"] or curriculum_report["curriculum_promoted"]:
                    print(json.dumps({k: row[k] for k in ("iteration", "steps", "mean_reward", "tracking_reward", "penalty_reward", "episodes", "remaining_clip_success", "curriculum_success_rate", "curriculum_coverage", "rollout_phase", "curriculum_phase", "curriculum_promoted", "curriculum_phase_min", "curriculum_phase_max", "curriculum_advanced", "curriculum_retreated", "stored_logprob_error_max", "policy_std_min", "mean_episode_steps", "position_failure_rate", "rotation_failure_rate", "height_failure_rate", "base_error_m", "proposed_action_max", "applied_action_max", "action_clip_fraction", "observation_clip_fraction", "seconds", "learning_rate")}), flush=True)
                iteration = i
                if i == 1 or i % config["checkpoint_interval"] == 0: save(i)
            save(iteration)
    except KeyboardInterrupt:
        save(iteration)
        print("Interrupted; saved latest completed PPO update.", flush=True)
    except Exception:
        recorder.capture(i, "training_exception", updater, env, force=True)
        raise
    finally:
        recorder.close()
        env.close()
    return run


def evaluate(config, reference, checkpoint, video=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = dict(config, num_envs=1, require_top_tread=False,
                  base_position_weight=saved["config"].get("base_position_weight", 3.),
                  landing_weight=saved["config"].get("landing_weight", 0.))
    env = GenesisTracker(config, reference, render=bool(video))
    for key in ("source_sha256", "asset_sha256", "stairs", "active_indices", "zoffset_m"):
        if saved["reference_metadata"][key] != env.meta[key]: raise ValueError(f"Evaluation mismatch: {key}")
    if saved.get("training_semantics_version") != 4 or "rsl_rl" not in saved:
        env.close()
        raise ValueError("Evaluation requires a new RSL-RL checkpoint; old PPO checkpoints are not supported.")
    from .rsl_update import RslPPOUpdater
    updater = RslPPOUpdater(saved["config"], 1, env.device)
    updater.algorithm.load(saved["rsl_rl"], load_cfg=None, strict=True)
    updater.algorithm.eval_mode()
    env.reset(env.all_indices, phase=0.)
    frames = []; errors = []; total = 0.
    try:
        for t in range(len(env.ref["qpos"])-1):
            with torch.no_grad(): action = updater.deterministic_action(env.observations())
            _, reward, done, info = env.step(action, autoreset=False)
            total += reward.item(); errors.append(info["base_error_m"].item())
            if video and t % 2 == 0:
                rgb, *_ = env.camera.render(rgb=True)
                frames.append(np.asarray(rgb).reshape(640, 960, 3))
            if done.item(): break
        feet = env.robot.get_links_pos(env.body_indices)[0, :2]
        top_tread = bool(env.top_tread_contact(env.all_indices, info["measured_contacts"])[0])
        trajectory_complete = bool(info["success"][0])
        report = dict(success=trajectory_complete and top_tread, trajectory_complete=trajectory_complete,
                      top_tread_reached=top_tread, final_foot_positions=feet.tolist(), completed_frames=t+1,
                      reference_frames=len(env.ref["qpos"]), mean_base_error_m=float(np.mean(errors)),
                      return_=total, final_base_position=info["final_base_position"][0].tolist(),
                      evaluation_phase=0., simulator="Genesis", device=str(env.device),
                      reference_sha256=env.meta["source_sha256"], training_iteration=saved["iteration"])
        Path(checkpoint).with_name("evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        if video:
            # Use in-process encoding to avoid inherited ffmpeg subprocess handle issues.
            # Reuse the source project's in-process PyAV encoder instead.
            from readable_mimic.render_genesis import GenesisVideoWriter
            Path(video).parent.mkdir(parents=True, exist_ok=True)
            with GenesisVideoWriter(video, 25, (960, 640)) as writer:
                for frame in frames: writer.append_data(frame)
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        env.close()


def main(command="train"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs/genesis_stage1.yaml"))
    parser.add_argument("--reference", default=str(ROOT / "data/processed/genesis_stairs.npz"))
    if command == "train":
        parser.add_argument("--num-envs", type=int)
        parser.add_argument("--iterations", type=int)
        parser.add_argument("--curriculum-phase-step", type=float)
        parser.add_argument("--base-position-weight", type=float)
        parser.add_argument("--landing-weight", type=float)
        parser.add_argument("--require-top-tread", action="store_true", default=None)
        parser.add_argument("--restart-curriculum-phase", type=float)
        parser.add_argument("--resume")
    elif command == "prepare":
        parser.add_argument("--motion")
        parser.add_argument("--foot-contact-tolerance", type=float)
    elif command == "evaluate":
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--video")
    else:
        raise ValueError(f"Unknown operation: {command}")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("num_envs", "iterations", "curriculum_phase_step", "base_position_weight",
                "landing_weight", "require_top_tread", "restart_curriculum_phase"):
        if getattr(args, key, None) is not None: config[key] = getattr(args, key)
    config["readable_mimic_root"] = str((ROOT / config["readable_mimic_root"]).resolve())
    config["asset_path"] = str((ROOT / config["asset_path"]).resolve())
    if getattr(args, "motion", None): config["motion_path"] = args.motion
    if getattr(args, "foot_contact_tolerance", None) is not None:
        config["foot_contact_tolerance"] = args.foot_contact_tolerance
    if command == "prepare": prepare(config, args.reference)
    elif command == "train":
        if not Path(args.reference).exists(): prepare(config, args.reference)
        train(config, args.reference, args.resume)
    else:
        evaluate(config, args.reference, args.checkpoint, args.video)


if __name__ == "__main__": main()
