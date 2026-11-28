"""Small asymmetric PPO for CPU experiments; serial MuJoCo rollouts."""
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
import yaml

from .env import TrackerEnv
from .scene import ROOT


def mlp(n, hidden, out):
    layers = []
    for h in hidden:
        layers.extend([nn.Linear(n, h), nn.ELU()]); n = h
    layers.append(nn.Linear(n, out))
    return nn.Sequential(*layers)


class Agent(nn.Module):
    def __init__(self, actor_dim, critic_dim, config):
        super().__init__()
        self.actor = mlp(actor_dim, config["hidden"], 23)
        self.critic = mlp(critic_dim, config["hidden"], 1)
        self.log_std = nn.Parameter(torch.full((23,), float(np.log(config["initial_std"]))))

    def distribution(self, obs):
        return Normal(self.actor(obs), self.log_std.clamp(-5, 2).exp())


def train(motion, config_path, iterations=None, num_envs=None, allow_synthetic=False):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if iterations is not None: cfg["iterations"] = iterations
    if num_envs is not None: cfg["num_envs"] = num_envs
    if min(cfg["iterations"], cfg["num_envs"], cfg["rollout_steps"], cfg["epochs"], cfg["minibatches"]) < 1:
        raise ValueError("Training counts must be positive")
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    torch.set_num_threads(2)
    envs = [TrackerEnv(motion, cfg["seed"]+i) for i in range(cfg["num_envs"])]
    if envs[0].clip["metadata"]["synthetic"] and not allow_synthetic:
        raise ValueError("Synthetic reference is for smoke checks. Pass --allow-synthetic explicitly.")
    if not envs[0].clip["metadata"].get("penetration_qa_pass", False):
        raise ValueError("Reference penetration exceeds 3cm or QA is missing. Align/repair and reprocess motion first.")
    device = torch.device(cfg["device"])
    agent = Agent(468, envs[0].critic_dim, cfg).to(device)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg["learning_rate"])
    states = [e.reset() for e in envs]
    run = ROOT / "output/runs" / __import__("datetime").datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps(dict(config=cfg, motion=str(Path(motion).resolve()),
        metadata=envs[0].clip["metadata"], backend="MuJoCo CPU prototype",
        deviations=["reduced serial environments", "no observation/domain randomization",
                    "prototype PD and termination", "torque saturation and velocity-limit penalties omitted"]), indent=2), encoding="utf-8")
    def tensor(x): return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    def checkpoint(iteration):
        torch.save(dict(agent=agent.state_dict(), optimizer=opt.state_dict(), config=cfg,
                        actor_dim=468, critic_dim=envs[0].critic_dim, iteration=iteration,
                        scene_sha256=envs[0].clip["metadata"]["scene_sha256"],
                        motion=str(Path(motion).resolve())), run / "checkpoint.pt")
    with (run / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["iteration", "steps", "mean_reward", "episodes", "success_rate", "mean_base_error_m", "curriculum_phase", "policy_loss", "value_loss", "kl", "learning_rate"])
        writer.writeheader()
        for iteration in range(1, cfg["iterations"]+1):
            obs, priv, acts, logps, values, rewards, dones = [], [], [], [], [], [], []
            successes, errors = [], []
            for _ in range(cfg["rollout_steps"]):
                aobs = tensor([s[0] for s in states]); cobs = tensor([s[1] for s in states])
                with torch.no_grad():
                    dist = agent.distribution(aobs); action = dist.sample()
                    value = agent.critic(cobs).squeeze(-1); lp = dist.log_prob(action).sum(-1)
                obs.append(aobs); priv.append(cobs); acts.append(action); logps.append(lp); values.append(value)
                r, done, next_states = [], [], []
                for e, a in zip(envs, action.cpu().numpy()):
                    state, reward, end, info = e.step(a)
                    errors.append(info["base_error_m"])
                    if end: successes.append(float(info["success"]))
                    next_states.append(e.reset() if end else state)
                    r.append(reward); done.append(end)
                rewards.append(tensor(r)); dones.append(tensor(done)); states = next_states
            with torch.no_grad():
                next_value = agent.critic(tensor([s[1] for s in states])).squeeze(-1)
            advantage = torch.zeros_like(torch.stack(rewards)); gae = torch.zeros(len(envs), device=device)
            for t in reversed(range(cfg["rollout_steps"])):
                nv = next_value if t == cfg["rollout_steps"]-1 else values[t+1]
                mask = 1-dones[t]
                delta = rewards[t] + cfg["gamma"]*mask*nv-values[t]
                gae = delta + cfg["gamma"]*cfg["gae_lambda"]*mask*gae
                advantage[t] = gae
            oldvalue = torch.stack(values).flatten()
            returns = (advantage + torch.stack(values)).flatten()
            adv = advantage.flatten(); adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            ao = torch.stack(obs).flatten(0, 1); co = torch.stack(priv).flatten(0, 1)
            actions = torch.stack(acts).flatten(0, 1); oldlp = torch.stack(logps).flatten()
            with torch.no_grad():
                olddist = agent.distribution(ao)
                oldmean, oldstd = olddist.loc.clone(), olddist.scale.clone()
            n = len(adv); minibatches = min(cfg["minibatches"], n)
            losses, kls = [], []
            for _ in range(cfg["epochs"]):
                for ix in torch.randperm(n, device=device).tensor_split(minibatches):
                    dist = agent.distribution(ao[ix]); newlp = dist.log_prob(actions[ix]).sum(-1)
                    ratio = (newlp-oldlp[ix]).exp()
                    policy_loss = -torch.min(ratio*adv[ix], ratio.clamp(1-cfg["clip"], 1+cfg["clip"])*adv[ix]).mean()
                    v = agent.critic(co[ix]).squeeze(-1)
                    # Value clipping is enabled for this prototype.
                    vclip = oldvalue[ix] + (v-oldvalue[ix]).clamp(-cfg["clip"], cfg["clip"])
                    value_loss = torch.max((v-returns[ix]).square(), (vclip-returns[ix]).square()).mean()
                    loss = policy_loss + cfg["value_coefficient"]*value_loss - cfg["entropy_coefficient"]*dist.entropy().sum(-1).mean()
                    if not torch.isfinite(loss): raise FloatingPointError("Nonfinite PPO loss")
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(agent.parameters(), cfg["max_grad_norm"]); opt.step()
                    losses.append((policy_loss.item(), value_loss.item()))
            with torch.no_grad():
                newdist = agent.distribution(ao)
                kl = torch.distributions.kl_divergence(Normal(oldmean, oldstd), newdist).sum(-1).mean().item()
            lr = opt.param_groups[0]["lr"]
            if kl > cfg["target_kl"]*2: lr = max(1e-6, lr/1.5)
            elif 0 < kl < cfg["target_kl"]/2: lr = min(1e-3, lr*1.5)
            for group in opt.param_groups: group["lr"] = lr
            row = dict(iteration=iteration, steps=iteration*cfg["rollout_steps"]*len(envs),
                       mean_reward=float(torch.stack(rewards).mean()), episodes=len(successes),
                       success_rate=float(np.mean(successes)) if successes else "",
                       mean_base_error_m=float(np.mean(errors)), curriculum_phase=float(np.mean([e.phase for e in envs])),
                       policy_loss=float(np.mean(losses, axis=0)[0]), value_loss=float(np.mean(losses, axis=0)[1]), kl=kl, learning_rate=lr)
            writer.writerow(row); f.flush()
            print(json.dumps(row), flush=True)
            if iteration % cfg["checkpoint_interval"] == 0: checkpoint(iteration)
        checkpoint(cfg["iterations"])
    print(f"Run saved: {run}")
    return run
