"""Bounded flight recorder: CPU samples, per-step summaries, and anomaly bundles."""
from collections import deque
from copy import deepcopy
import json

import torch


ACTOR_SLICES = dict(history=(0, 375), heights=(375, 438), contacts=(438, 465), goal=(465, 468))


class FlightRecorder:
    def __init__(self, run, config):
        self.run, self.config = run, config
        self.enabled = config.get("diagnostics", True)
        self.ring = deque(maxlen=96)
        self.bundles = 0
        self.capture_counts = {}
        self.capture_iterations = {}
        self.pending = None
        self.stream = (run / "step_diagnostics.jsonl").open("w", encoding="utf-8") if self.enabled else None

    @torch.no_grad()
    def begin_step(self, iteration, step, env, state, action):
        if not self.enabled:
            return
        ids = action.abs().amax(-1).topk(min(3, env.num_envs)).indices
        self.pending = dict(iteration=iteration, step=step, env_ids=ids.cpu(),
            actor=state[0][ids].cpu().clone(), critic=state[1][ids].cpu().clone(),
            raw_action=action[ids].cpu().clone(), frame=env.index[ids].cpu().clone(),
            physics_before=[x[ids].cpu().clone() for x in env.state()])

    @torch.no_grad()
    def record(self, iteration, step, env, updater, state, action, following, reward, done, info, before):
        if not self.enabled:
            return
        worst_action = int(action.abs().amax(-1).argmax())
        worst_error = int(info["base_error_m"].argmax())
        ids = torch.tensor(sorted({0, worst_action, worst_error}), device=action.device)
        mean, std = updater.algorithm.actor.output_distribution_params
        row = dict(iteration=iteration, step=step, phase=env.phase,
                   reward_mean=reward.mean().item(), reward_min=reward.min().item(),
                   raw_action_max=action.abs().max().item(), mean_action_max=mean.abs().max().item(),
                   policy_std_min=std.min().item(), policy_std_max=std.max().item(),
                   base_error_max=info["base_error_m"].max().item(),
                   action_clip_fraction=info["action_clip_fraction"].mean().item(),
                   done_count=int(done.sum()), worst_action_env=worst_action, worst_error_env=worst_error,
                   phase_min=env.curriculum.phases.min().item(), phase_max=env.curriculum.phases.max().item(),
                   episode_groups=[], reset_audit=getattr(env, "last_reset_report", {}),
                   observation_groups={key: state[0][:, a:b].abs().max().item()
                                       for key, (a, b) in ACTOR_SLICES.items()})
        for frame in info["start_frame"].unique().tolist():
            mask = info["start_frame"] == frame
            row["episode_groups"].append(dict(start_frame=frame, episodes=int(mask.sum()),
                successes=int(info["success"][mask].sum()),
                terminal_frame_mean=info["completed_frames"][mask].float().mean().item(),
                position_failures=int(info["position_failure"][mask].sum()),
                rotation_failures=int(info["rotation_failure"][mask].sum())))
        row["proprio_groups"] = {key: state[0][:, :375].reshape(-1, 5, 75)[:, :, a:b].abs().max().item()
                                 for key, (a,b) in dict(angular=(0,3), gravity=(3,6), joints=(6,29),
                                                       joint_velocities=(29,52), previous_actions=(52,75)).items()}
        self.stream.write(json.dumps(row, allow_nan=False)+"\n")
        # Copies are essential: env tensors and RSL's distribution cache are mutable.
        sample = dict(summary=row, env_ids=ids.cpu(), actor=state[0][ids].cpu().clone(),
                      critic=state[1][ids].cpu().clone(), following_actor=following[0][ids].cpu().clone(),
                      raw_action=action[ids].cpu().clone(), policy_mean=mean[ids].cpu().clone(),
                      policy_std=std[ids].cpu().clone(), reward=reward[ids].cpu().clone(),
                      done=done[ids].cpu().clone(),
                      frame_before=before[0][ids].cpu().clone(), age_before=before[1][ids].cpu().clone(),
                      frame_after=env.index[ids].cpu().clone(),
                      physics_after=[x[ids].cpu().clone() for x in env.state()],
                      reference_before=env.ref["qpos"][before[0][ids]].cpu().clone(),
                      reference_velocity_before=env.ref["qvel"][before[0][ids]].cpu().clone(),
                      reference_contact_flags=env.ref["contact_flags"][before[0][ids]].cpu().clone(),
                      terms={k: v[ids].cpu().clone() for k, v in info["reward_terms"].items()})
        sample.update(contacts=info["measured_contacts"][ids].cpu().clone(),
                      target=info["target_joint_position"][ids].cpu().clone(),
                      terminal_base_position=info["final_base_position"][ids].cpu().clone())
        self.ring.append(sample)

    def flush(self):
        if self.stream:
            self.stream.flush()

    def capture(self, iteration, reason, updater, env, force=False):
        if not self.enabled or (not force and (self.capture_counts.get(reason, 0) >= self.config.get("diagnostic_max_bundles", 3)
                                               or iteration-self.capture_iterations.get(reason, -100) < 25)):
            return
        self.flush()
        path = self.run / f"anomaly_{iteration:06d}_{reason}.pt"
        storage = updater.algorithm.storage
        selected_rollout = None
        if storage.distribution_params is not None:
            count = storage.step or storage.num_transitions_per_env
            ids = storage.actions[:count].abs().amax((0, 2)).topk(min(3, env.num_envs)).indices
            selected_rollout = dict(env_ids=ids.cpu(),
                actor=storage.observations["actor"][:count, ids].cpu().clone(),
                critic=storage.observations["critic"][:count, ids].cpu().clone(),
                actions=storage.actions[:count, ids].cpu().clone(),
                logprob=storage.actions_log_prob[:count, ids].cpu().clone(),
                distribution=[p[:count, ids].cpu().clone() for p in storage.distribution_params])
        # Includes the CURRENT policy, optimizer, RNG, and sampled previous 96 steps.
        # This is forensic evidence, not an exact physics-state resume checkpoint.
        torch.save(dict(reason=reason, iteration=iteration, config=self.config,
                        curriculum_phase=env.phase, rsl_rl=deepcopy(updater.algorithm.save()),
                        audit=getattr(updater, "last_audit", {}), trace=list(self.ring),
                        selected_rollout=selected_rollout, curriculum_phases=env.curriculum.phases.cpu(),
                        last_input=self.pending,
                        reference_metadata=env.meta, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None), path)
        self.bundles += 1
        self.capture_counts[reason] = self.capture_counts.get(reason, 0)+1
        self.capture_iterations[reason] = iteration
        print(f"Diagnostic capture: {reason}; {path}", flush=True)

    def close(self):
        if self.stream:
            self.stream.close()
