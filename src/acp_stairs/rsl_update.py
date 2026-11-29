"""Native RSL-RL PPO and KL-adaptive schedule; passive rollout diagnostics."""
import math

import torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage


class RslPPOUpdater:
    def __init__(self, config, num_envs, device):
        if config["target_kl"] <= 0:
            raise ValueError("KL target must be positive")
        self.config, self.device, self.num_envs = config, device, num_envs
        groups = {"actor": ["actor"], "critic": ["critic"]}
        obs = self.observations((torch.zeros(num_envs, 468, device=device),
                                 torch.zeros(num_envs, config.get("critic_dim", 353), device=device)))
        actor = MLPModel(obs, groups, "actor", 23, hidden_dims=config["hidden"],
                         activation="elu", obs_normalization=False,
                         distribution_cfg=dict(class_name="rsl_rl.modules.distribution:GaussianDistribution",
                                               init_std=config["initial_std"], std_type="log",
                                               std_range=(math.exp(-5), math.exp(2)))).to(device)
        critic = MLPModel(obs, groups, "critic", 1, hidden_dims=config["hidden"],
                          activation="elu", obs_normalization=False).to(device)
        storage = RolloutStorage("rl", num_envs, config["rollout_steps"], obs, [23], str(device))
        self.algorithm = PPO(actor, critic, storage,
            num_learning_epochs=config["epochs"], num_mini_batches=config["minibatches"],
            clip_param=config["clip"], gamma=config["gamma"], lam=config["gae_lambda"],
            value_loss_coef=config["value_coefficient"], entropy_coef=config["entropy_coefficient"],
            learning_rate=config["learning_rate"], max_grad_norm=config["max_grad_norm"],
            desired_kl=config["target_kl"], schedule="adaptive", device=str(device))

    def observations(self, state):
        return TensorDict(dict(actor=state[0], critic=state[1]), batch_size=[self.num_envs], device=self.device)

    def act(self, state):
        return self.algorithm.act(self.observations(state))

    def deterministic_action(self, state):
        return self.algorithm.actor(self.observations(state))

    def process_step(self, following, reward, done):
        # End of the reference is a task terminal, not a time-limit truncation.
        self.algorithm.process_env_step(self.observations(following), reward, done, {})

    def update(self, final_state):
        alg = self.algorithm
        with torch.no_grad():
            alg.compute_returns(self.observations(final_state))
            obs = alg.storage.observations.flatten(0, 1)
            old_params = tuple(p.flatten(0, 1).clone() for p in alg.storage.distribution_params)
            # A frozen policy must reconstruct the distribution used for collection.
            # Check BEFORE optimization, so storage/reset corruption is distinguishable
            # from a large optimizer step. Chunk to avoid a second full-rollout MLP graph.
            mean_error, logprob_error = 0., 0.
            actions = alg.storage.actions.flatten(0, 1)
            stored_logprob = alg.storage.actions_log_prob.flatten()
            for start in range(0, len(obs), 4096):
                end = start+4096
                alg.actor.distribution.update(alg.actor(obs[start:end]))
                params = alg.actor.output_distribution_params
                mean_error = max(mean_error, (params[0]-old_params[0][start:end]).abs().max().item())
                logprob_error = max(logprob_error, (alg.actor.get_output_log_prob(actions[start:end])-stored_logprob[start:end]).abs().max().item())
            audit = dict(stored_mean_error_max=mean_error,
                         stored_logprob_error_max=logprob_error,
                         policy_std_min=old_params[1].min().item(), policy_std_max=old_params[1].max().item(),
                         return_min=alg.storage.returns.min().item(), return_max=alg.storage.returns.max().item())
            self.last_audit = audit
            if not all(math.isfinite(v) for v in audit.values()) or mean_error > 1e-3 or logprob_error > .05:
                raise RuntimeError(f"Frozen-policy rollout integrity failed before PPO update: {audit}")
        losses, stats = alg.update()
        if not all(math.isfinite(v) for v in losses.values()):
            raise FloatingPointError("RSL-RL produced nonfinite losses")
        return dict(policy_loss=losses["surrogate"], value_loss=losses["value"], entropy=-losses["entropy"],
                    optimizer_steps=self.config["epochs"]*self.config["minibatches"],
                    learning_rate=stats["Optimizer/learning_rate"],
                    policy_std_mean=stats["Model/mean_policy_std"], **audit)
