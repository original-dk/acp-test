from copy import deepcopy

import pytest
import torch

from acp_stairs.rsl_update import RslPPOUpdater


def config():
    return dict(hidden=[16, 8], initial_std=.3, rollout_steps=4, epochs=2, minibatches=2,
                clip=.2, gamma=.99, gae_lambda=.95, value_coefficient=1., entropy_coefficient=.006,
                max_grad_norm=1., target_kl=.02, learning_rate=1e-5)


def collect(updater, device):
    values, rewards, dones = [], [], []
    for t in range(4):
        state = (torch.randn(2, 468, device=device), torch.randn(2, 353, device=device))
        with torch.no_grad():
            action = updater.act(state)
            values.append(updater.algorithm.transition.values.squeeze(-1).clone())
            assert action.shape == (2, 23)
        following = (torch.randn(2, 468, device=device), torch.randn(2, 353, device=device))
        reward = torch.tensor([.1, -.2], device=device)
        done = torch.tensor([t in (1, 3), False], device=device)
        updater.process_step(following, reward, done)
        rewards.append(reward); dones.append(done)
    expected = torch.zeros(4, 2, device=device)
    with torch.no_grad():
        last = updater.algorithm.critic(updater.observations(following)).squeeze(-1)
        gae = torch.zeros(2, device=device)
        for t in reversed(range(4)):
            nv = last if t == 3 else values[t+1]
            mask = (~dones[t]).float()
            gae = rewards[t]+.99*mask*nv-values[t]+.99*.95*mask*gae
            expected[t] = gae+values[t]
    return following, expected


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required"))])
def test_official_rsl_gae_asymmetric_observations_update_and_checkpoint(device):
    torch.manual_seed(17)
    updater = RslPPOUpdater(config(), 2, device)
    before = deepcopy(updater.algorithm.save())
    state = (torch.randn(2, 468, device=device), torch.randn(2, 353, device=device))
    with torch.no_grad():
        actor = updater.deterministic_action(state)
        torch.testing.assert_close(actor, updater.deterministic_action((state[0], state[1]*100)))
    final, expected = collect(updater, device)
    metrics = updater.update(final)
    torch.testing.assert_close(updater.algorithm.storage.returns.squeeze(-1), expected)
    assert metrics["optimizer_steps"] > 0 and metrics["kl"] <= .04
    saved = updater.algorithm.save()
    for key in ("actor_state_dict", "critic_state_dict"):
        assert any(not torch.equal(before[key][k], v) for k,v in saved[key].items())
    restored = RslPPOUpdater(config(), 2, device)
    restored.algorithm.load(saved, load_cfg=None, strict=True)
    torch.testing.assert_close(restored.deterministic_action(final), updater.deterministic_action(final))


def test_rsl_kl_guard_restores_native_weights_and_optimizer(tmp_path):
    torch.manual_seed(19)
    cfg = dict(config(), epochs=2, device="cpu", kl_max_retries=0)
    updater = RslPPOUpdater(cfg, 2, "cpu")
    warm_final, _ = collect(updater, "cpu")
    assert updater.update(warm_final)["optimizer_steps"] > 0
    assert updater.algorithm.optimizer.state
    updater.algorithm.learning_rate = 1.
    for group in updater.algorithm.optimizer.param_groups: group["lr"] = 1.
    before = deepcopy(updater.algorithm.save())
    final, _ = collect(updater, "cpu")
    updater.diagnostic_dir = tmp_path
    metrics = updater.update(final)
    assert metrics["kl_early_stop"] and metrics["max_attempted_kl"] > .04
    assert metrics["kl"] == 0 and metrics["optimizer_steps"] == 0
    after = updater.algorithm.save()
    for key in ("actor_state_dict", "critic_state_dict"):
        for name, value in before[key].items():
            torch.testing.assert_close(after[key][name], value, rtol=0, atol=0)
    before_state = before["optimizer_state_dict"]["state"]
    after_state = after["optimizer_state_dict"]["state"]
    assert before_state.keys() == after_state.keys()
    for key, state in before_state.items():
        for name, value in state.items():
            torch.testing.assert_close(after_state[key][name], value, rtol=0, atol=0)
    assert updater.algorithm.learning_rate == pytest.approx(.5)
    bundle_path = next(tmp_path.glob("ppo_rejection_*.pt"))
    bundle = torch.load(bundle_path, weights_only=False)
    replay = RslPPOUpdater(cfg, 2, "cpu")
    replay.algorithm.load(bundle["before"], load_cfg=None, strict=True)
    storage = replay.algorithm.storage
    storage.observations.copy_(bundle["observations"])
    for name, value in bundle["buffers"].items():
        getattr(storage, name).copy_(value)
    storage.distribution_params = bundle["distribution_params"]
    storage.step = storage.num_transitions_per_env
    torch.set_rng_state(bundle["torch_rng"])
    replay_metrics = replay.update(bundle["final_state"])
    assert replay_metrics["max_attempted_kl"] == pytest.approx(metrics["max_attempted_kl"], rel=1e-5)


def test_rsl_stores_raw_sample_while_environment_applies_projected_target():
    from acp_stairs.genesis_env import GenesisTracker
    updater = RslPPOUpdater(config(), 2, "cpu")
    with torch.no_grad():
        updater.algorithm.actor.mlp.output_layer.weight.zero_()
        updater.algorithm.actor.mlp.output_layer.bias.fill_(1000.)
        state = (torch.zeros(2, 468), torch.zeros(2, 353))
        raw = updater.act(state)
        original = raw.clone()
    env = GenesisTracker.__new__(GenesisTracker)
    env.num_envs = 2; env.active = list(range(23)); env.default = torch.zeros(29)
    env.joint_bounds = torch.tensor([[-1.5, 1.5]]*29); env.action_clip = 10.
    applied, target = env.project_action(raw)
    updater.process_step(state, torch.zeros(2), torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(updater.algorithm.storage.actions[0], original)
    torch.testing.assert_close(raw, original)
    assert applied.abs().max() <= 6. and target.abs().max() <= 1.5


def test_integrity_check_detects_corrupted_rollout_before_optimizer():
    updater = RslPPOUpdater(config(), 2, "cpu")
    final, _ = collect(updater, "cpu")
    before = deepcopy(updater.algorithm.actor.state_dict())
    updater.algorithm.storage.distribution_params[0][0, 0, 0] += 2.
    with pytest.raises(RuntimeError, match="integrity failed before PPO"):
        updater.update(final)
    for name, value in updater.algorithm.actor.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)


def test_backtracking_retries_same_batch_at_fixed_rate_and_keeps_update():
    torch.manual_seed(23)
    cfg = dict(config(), learning_rate=.01, kl_max_retries=12)
    updater = RslPPOUpdater(cfg, 2, "cpu")
    before = deepcopy(updater.algorithm.actor.state_dict())
    final, _ = collect(updater, "cpu")
    metrics = updater.update(final)
    assert updater.algorithm.schedule == "fixed"
    assert metrics["update_retry_count"] > 0
    assert metrics["optimizer_steps"] > 0 and not metrics["kl_early_stop"]
    assert metrics["kl"] <= .04
    rates = [x["learning_rate"] for x in metrics["update_attempts"]]
    assert all(b == pytest.approx(a*.5) for a,b in zip(rates,rates[1:]))
    assert any(not torch.equal(before[k], v) for k,v in updater.algorithm.actor.state_dict().items())


def test_native_scheduler_cannot_raise_rate_from_below_its_old_floor():
    torch.manual_seed(25)
    cfg = dict(config(), learning_rate=1e-7)
    updater = RslPPOUpdater(cfg, 2, "cpu")
    final, _ = collect(updater, "cpu")
    metrics = updater.update(final)
    assert metrics["update_learning_rate"] == pytest.approx(1e-7)
    assert metrics["learning_rate"] < 1e-5
