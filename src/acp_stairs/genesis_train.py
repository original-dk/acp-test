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
from torch.distributions import Normal
import yaml

from .genesis_data import prepare
from .genesis_env import GenesisTracker
from .ppo import Agent
from .scene import ROOT


def ppo_update(agent, optimizer, rollout, last_value, config):
    obs, privileged, action, oldlp, value, reward, done = [torch.stack(x) for x in rollout]
    advantage = torch.zeros_like(reward); gae = torch.zeros_like(last_value)
    for t in reversed(range(len(reward))):
        following = last_value if t == len(reward)-1 else value[t+1]
        mask = 1-done[t].float()
        delta = reward[t]+config["gamma"]*mask*following-value[t]
        gae = delta+config["gamma"]*config["gae_lambda"]*mask*gae
        advantage[t] = gae
    returns = (advantage+value).flatten()
    adv = advantage.flatten(); adv = (adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
    obs = obs.flatten(0, 1); privileged = privileged.flatten(0, 1)
    action = action.flatten(0, 1); oldlp = oldlp.flatten(); value = value.flatten()
    with torch.no_grad():
        olddist = agent.distribution(obs)
        oldmean, oldstd = olddist.loc.clone(), olddist.scale.clone()
    losses = []
    for _ in range(config["epochs"]):
        for ids in torch.randperm(len(adv), device=adv.device).tensor_split(min(config["minibatches"], len(adv))):
            dist = agent.distribution(obs[ids])
            ratio = (dist.log_prob(action[ids]).sum(-1)-oldlp[ids]).exp()
            policy = -torch.minimum(ratio*adv[ids], ratio.clamp(1-config["clip"], 1+config["clip"])*adv[ids]).mean()
            predicted = agent.critic(privileged[ids]).squeeze(-1)
            clipped = value[ids]+(predicted-value[ids]).clamp(-config["clip"], config["clip"])
            vloss = torch.maximum((predicted-returns[ids]).square(), (clipped-returns[ids]).square()).mean()
            entropy = dist.entropy().sum(-1).mean()
            loss = policy+config["value_coefficient"]*vloss-config["entropy_coefficient"]*entropy
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite PPO loss")
            optimizer.zero_grad(); loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(agent.parameters(), config["max_grad_norm"])
            if not torch.isfinite(grad): raise FloatingPointError("Nonfinite PPO gradient")
            optimizer.step()
            losses.append([policy.item(), vloss.item(), entropy.item()])
    with torch.no_grad():
        kl = torch.distributions.kl_divergence(Normal(oldmean, oldstd), agent.distribution(obs)).sum(-1).mean().item()
    lr = optimizer.param_groups[0]["lr"]
    if kl > config["target_kl"]*2: lr = max(1e-6, lr/1.5)
    elif 0 < kl < config["target_kl"]/2: lr = min(1e-3, lr*1.5)
    for group in optimizer.param_groups: group["lr"] = lr
    means = np.mean(losses, axis=0)
    return dict(policy_loss=float(means[0]), value_loss=float(means[1]), entropy=float(means[2]), kl=kl, learning_rate=lr)


def train(config, reference, resume=None):
    for key in ("num_envs", "iterations", "rollout_steps", "epochs", "minibatches"):
        if config[key] < 1: raise ValueError(f"{key} must be positive")
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    env = GenesisTracker(config, reference)
    agent = Agent(env.actor_dim, env.critic_dim, config).to(env.device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=config["learning_rate"])
    iteration = 0; steps = 0
    if resume:
        saved = torch.load(resume, map_location=env.device, weights_only=False)
        if saved["reference_metadata"] != env.meta:
            # Absolute root paths can differ after server migration; compare content and terrain.
            for key in ("source_sha256", "asset_sha256", "stairs", "active_indices", "zoffset_m"):
                if saved["reference_metadata"][key] != env.meta[key]:
                    raise ValueError(f"Resume reference mismatch: {key}")
        agent.load_state_dict(saved["agent"]); optimizer.load_state_dict(saved["optimizer"])
        iteration = saved["iteration"]; steps = saved["steps"]
        if saved.get("training_semantics_version", 1) >= 2:
            env.phase = saved["curriculum_phase"]
        else:
            env.phase = config["initial_phase"]
            print("Legacy checkpoint: retained networks/optimizer, reset unverified CSI phase to initial_phase.", flush=True)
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
                    algorithm="asymmetric PPO, ACP Stage 1",
                    training_semantics_version=2,
                    reward_log_units="weighted contribution per control step, including dt=0.02",
                    deviations=["Genesis instead of Isaac Lab", "readable-mimic PD and armature",
                                "six wrists held at zero by PD, 23 policy actions",
                                "analytic exact box height scan instead of LiDAR map",
                                "no domain randomization or observation noise",
                                "torque-limit loss uses explicit PD estimate before clamp",
                                "contact sensor ownership is closest-ancestor grouping"])
    (run / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (ROOT / "output/latest_genesis_run.txt").write_text(str(run), encoding="utf-8")
    def save(i):
        payload = dict(agent=agent.state_dict(), optimizer=optimizer.state_dict(), config=config,
                       reference_metadata=env.meta, reference=str(Path(reference).resolve()),
                       iteration=i, steps=steps, curriculum_phase=env.phase,
                       training_semantics_version=2,
                       torch_rng=torch.get_rng_state(), python_rng=random.getstate(), numpy_rng=np.random.get_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if env.device.type == "cuda" else None)
        temporary = run / "checkpoint.tmp"
        torch.save(payload, temporary); temporary.replace(run / "checkpoint.pt")
    print(f"Training output: {run}", flush=True)
    state = env.observations()
    clock = time.perf_counter()
    try:
        with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
            writer = None
            # iterations is the final iteration target when resuming.
            for i in range(iteration+1, config["iterations"]+1):
                start = time.perf_counter()
                rollout = [[] for _ in range(7)]
                success, current_success, episode_returns, errors, frame_progress = [], [], [], [], []
                episode_steps, start_frames = [], []
                failures = {k: [] for k in ("position_failure", "rotation_failure", "height_failure", "numerical_failure")}
                rollout_phase = env.phase
                term_totals = {}
                for _ in range(config["rollout_steps"]):
                    with torch.no_grad():
                        dist = agent.distribution(state[0]); action = dist.sample()
                        value = agent.critic(state[1]).squeeze(-1)
                        lp = dist.log_prob(action).sum(-1)
                    following, reward, done, info = env.step(action)
                    if not torch.isfinite(following[0]).all() or not torch.isfinite(reward).all():
                        raise FloatingPointError("Nonfinite Genesis rollout")
                    for bucket, item in zip(rollout, (*state, action, lp, value, reward, done)):
                        bucket.append(item.detach())
                    state = following
                    success.extend(info["success"].tolist()); episode_returns.extend(info["episode_return"].tolist())
                    current_success.extend(info["success"][info["current_phase_episode"]].tolist())
                    episode_steps.extend(info["episode_steps"].tolist()); start_frames.extend(info["start_frame"].tolist())
                    for key in failures: failures[key].extend(info[key].tolist())
                    frame_progress.extend(info["completed_frames"].tolist())
                    errors.append(info["base_error_m"].mean().item())
                    for key, values in info["reward_terms"].items():
                        term_totals[key] = term_totals.get(key, 0.)+.02*values.mean().item()/config["rollout_steps"]
                with torch.no_grad(): last = agent.critic(state[1]).squeeze(-1)
                losses = ppo_update(agent, optimizer, rollout, last, config)
                curriculum_report = env.advance_curriculum()
                steps += config["rollout_steps"]*env.num_envs
                row = dict(iteration=i, steps=steps, mean_reward=torch.stack(rollout[5]).mean().item(),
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
                           tracking_reward=sum(v for k, v in term_totals.items() if k.startswith(("base_", "joint_pos", "joint_vel", "contact_label", "contact_base", "contact_global"))),
                           penalty_reward=sum(v for k, v in term_totals.items() if not k.startswith(("base_", "joint_pos", "joint_vel", "contact_label", "contact_base", "contact_global"))),
                           seconds=time.perf_counter()-start, total_seconds=time.perf_counter()-clock,
                           **losses, **{f"reward_{k}": v for k, v in term_totals.items()})
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); file.flush()
                print(json.dumps({k: row[k] for k in ("iteration", "steps", "mean_reward", "tracking_reward", "penalty_reward", "episodes", "remaining_clip_success", "curriculum_success_rate", "curriculum_coverage", "rollout_phase", "curriculum_phase", "curriculum_promoted", "mean_episode_steps", "position_failure_rate", "rotation_failure_rate", "height_failure_rate", "base_error_m", "seconds", "kl")}), flush=True)
                iteration = i
                if i == 1 or i % config["checkpoint_interval"] == 0: save(i)
            save(iteration)
    except KeyboardInterrupt:
        save(iteration)
        print("Interrupted; saved latest completed PPO update.", flush=True)
    finally:
        env.close()
    return run


def evaluate(config, reference, checkpoint, video=None):
    config = dict(config, num_envs=1)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    env = GenesisTracker(config, reference, render=bool(video))
    for key in ("source_sha256", "asset_sha256", "stairs", "active_indices", "zoffset_m"):
        if saved["reference_metadata"][key] != env.meta[key]: raise ValueError(f"Evaluation mismatch: {key}")
    agent = Agent(468, 727, saved["config"]).to(env.device)
    agent.load_state_dict(saved["agent"]); agent.eval()
    env.reset(env.all_indices, phase=0.)
    frames = []; errors = []; total = 0.
    try:
        for t in range(len(env.ref["qpos"])-1):
            with torch.no_grad(): action = agent.actor(env.observations()[0])
            _, reward, done, info = env.step(action, autoreset=False)
            total += reward.item(); errors.append(info["base_error_m"].item())
            if video and t % 2 == 0:
                rgb, *_ = env.camera.render(rgb=True)
                frames.append(np.asarray(rgb).reshape(640, 960, 3))
            if done.item(): break
        report = dict(success=bool(info["success"][0]), completed_frames=t+1,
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
        parser.add_argument("--resume")
    elif command == "prepare":
        parser.add_argument("--motion")
    elif command == "evaluate":
        parser.add_argument("--checkpoint", required=True)
        parser.add_argument("--video")
    else:
        raise ValueError(f"Unknown operation: {command}")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    for key in ("num_envs", "iterations"):
        if getattr(args, key, None) is not None: config[key] = getattr(args, key)
    config["readable_mimic_root"] = str((ROOT / config["readable_mimic_root"]).resolve())
    config["asset_path"] = str((ROOT / config["asset_path"]).resolve())
    if getattr(args, "motion", None): config["motion_path"] = args.motion
    if command == "prepare": prepare(config, args.reference)
    elif command == "train":
        if not Path(args.reference).exists(): prepare(config, args.reference)
        train(config, args.reference, args.resume)
    else:
        evaluate(config, args.reference, args.checkpoint, args.video)


if __name__ == "__main__": main()
