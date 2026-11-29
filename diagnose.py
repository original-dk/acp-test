"""Compare a frozen checkpoint at both sides of a curriculum transition."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from acp_stairs.genesis_env import GenesisTracker
from acp_stairs.rsl_update import RslPPOUpdater
from acp_stairs.scene import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=ROOT / "configs/genesis_stage1.yaml")
    parser.add_argument("--reference", default=ROOT / "data/processed/genesis_stairs.npz")
    parser.add_argument("--phases", nargs="+", type=float, default=[.85, .8])
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=120)
    args = parser.parse_args()
    if args.steps < 1 or args.num_envs < 1 or any(not 0 <= p <= 1 for p in args.phases):
        parser.error("Positive steps/env count and phases in [0, 1] required")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    # Preserve policy/environment semantics; only paths, device and batch size are local.
    for key, value in saved["config"].items():
        if key not in ("device", "num_threads", "readable_mimic_root", "asset_path", "motion_path"):
            config[key] = value
    for key in ("readable_mimic_root", "asset_path", "motion_path"):
        config[key] = str((ROOT / config[key]).resolve())
    # Report clip completion separately from the stricter physical landing check.
    config["require_top_tread"] = False
    config["num_envs"] = args.num_envs
    config["critic_dim"] = saved["config"].get("critic_dim", 727)
    output = ROOT / "output" / f"diagnosis-{time.time_ns()}"
    output.mkdir(parents=True)
    env = GenesisTracker(config, args.reference)
    try:
        for key in ("source_sha256", "asset_sha256", "stairs", "active_indices", "zoffset_m"):
            if saved["reference_metadata"][key] != env.meta[key]:
                raise ValueError(f"Checkpoint/reference mismatch: {key}")
        updater = RslPPOUpdater(config, env.num_envs, env.device)
        updater.algorithm.load(saved["rsl_rl"], load_cfg=None, strict=True)
        updater.algorithm.eval_mode()
        report = []
        for phase in args.phases:
            for mode in ("deterministic", "stochastic", "reference_pd"):
                torch.manual_seed(config["seed"])
                np.random.seed(config["seed"])
                env.reset(env.all_indices, phase=phase)
                state = env.observations()
                trace = []
                first_failure = torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long)
                successes = failures = 0
                first_episode_successes = first_episode_top_tread_successes = 0
                finished_once = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)
                for step in range(args.steps):
                    with torch.no_grad():
                        mean = updater.deterministic_action(state)
                        if mode == "reference_pd":
                            k = (env.index+1).clamp_max(len(env.ref["qpos"])-1)
                            action = (env.ref["qpos"][k, 7:][:, env.active]-env.default[env.active])/.25
                        elif mode == "stochastic":
                            updater.algorithm.actor.distribution.update(mean)
                            action = updater.algorithm.actor.distribution.sample()
                        else:
                            action = mean
                    sample = dict(step=step, frame=env.index.cpu().clone(), age=env.age.cpu().clone(),
                                  actor=state[0].cpu().clone(), critic=state[1].cpu().clone(),
                                  policy_mean=mean.cpu().clone(), raw_action=action.cpu().clone(),
                                  physics=[x.cpu().clone() for x in env.state()])
                    try:
                        following, reward, done, info = env.step(action, autoreset=False)
                    except Exception:
                        torch.save(dict(trace=trace, failed_input=sample), output / f"failed_{phase:.2f}_{mode}.pt")
                        raise
                    sample.update(reward=reward.cpu().clone(), done=done.cpu().clone(),
                                  terms={k: v.cpu().clone() for k, v in info["reward_terms"].items()},
                                  contacts=info["measured_contacts"].cpu().clone(),
                                  target=info["target_joint_position"].cpu().clone(),
                                  base_error=info["base_error_m"].cpu().clone(),
                                  position_failure=info["position_failure"].cpu().clone(),
                                  rotation_failure=info["rotation_failure"].cpu().clone())
                    trace.append(sample)
                    ids = info["finished_env_ids"]
                    first = ~finished_once[ids]
                    if first.any():
                        landed = env.top_tread_contact(ids, info["measured_contacts"])
                        first_episode_successes += int((first & info["success"]).sum())
                        first_episode_top_tread_successes += int((first & info["success"] & landed).sum())
                    finished_once[ids] = True
                    bad = ids[~info["success"]]
                    first_failure[bad[first_failure[bad] < 0]] = step
                    successes += int(info["success"].sum())
                    failures += len(bad)
                    # Reset to the same tested phase, never the training curriculum.
                    env.reset(ids, phase=phase)
                    state = env.observations() if len(ids) else following
                filename = f"phase_{phase:.2f}_{mode}.pt"
                torch.save(trace, output / filename)
                result = dict(phase=phase, mode=mode, successes=successes, failures=failures,
                              first_episodes_completed=int(finished_once.sum()),
                              first_episode_successes=first_episode_successes,
                              first_episode_top_tread_successes=first_episode_top_tread_successes,
                              first_failure_step=first_failure.cpu().tolist(),
                              raw_action_max=max(x["raw_action"].abs().max().item() for x in trace),
                              mean_reward=float(torch.stack([x["reward"] for x in trace]).mean()), trace=filename)
                report.append(result)
                print(json.dumps(result), flush=True)
        (output / "report.json").write_text(json.dumps(dict(checkpoint=str(Path(args.checkpoint).resolve()),
            training_iteration=saved["iteration"], config=config, results=report), indent=2), encoding="utf-8")
        print(f"Diagnosis output: {output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
