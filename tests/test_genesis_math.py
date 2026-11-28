import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from acp_stairs.torch_geometry import height_field, local, quat_matrix, yaw_matrix
from acp_stairs.genesis_train import ppo_update
from acp_stairs.ppo import Agent


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required"))])
def test_batched_rotations_scans_and_invalid_contact_mask(device):
    rotations = Rotation.from_euler("xyz", [[.2, -.3, .6], [-.1, .4, -.8]])
    quats = torch.tensor(rotations.as_quat(scalar_first=True), dtype=torch.float32, device=device)
    np.testing.assert_allclose(quat_matrix(quats).cpu(), rotations.as_matrix(), atol=1e-6)
    yaw = yaw_matrix(quats)
    eye = yaw @ yaw.transpose(-1, -2)
    torch.testing.assert_close(eye, torch.eye(3, device=device).expand(2, 3, 3))
    stairs = dict(start_x=1., count=3, run=.3, rise=.1, width=1., landing=.5)
    xy = torch.tensor([[[.5, 0], [1.1, 0], [1.4, 0], [1.7, 0], [1.1, 2]]], device=device)
    torch.testing.assert_close(height_field(xy, stairs), torch.tensor([[0., .1, .2, .3, 0]], device=device))
    world = torch.ones(2, 9, 3, device=device); base = torch.ones(2, 3, device=device)*2
    transformed = local(world, base, yaw)
    valid = torch.zeros(2, 9, dtype=torch.bool, device=device)
    assert torch.where(valid[:, :, None], transformed, 0).count_nonzero() == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required"))])
def test_asymmetric_ppo_updates_actor_and_critic(device):
    cfg = dict(hidden=[16, 8], initial_std=.3, epochs=2, minibatches=2,
               clip=.2, gamma=.99, gae_lambda=.95, value_coefficient=1.,
               entropy_coefficient=.006, max_grad_norm=1., target_kl=.02)
    torch.manual_seed(7)
    agent = Agent(468, 727, cfg).to(device)
    optimizer = torch.optim.Adam(agent.parameters(), lr=1e-4)
    before_actor = [p.detach().clone() for p in agent.actor.parameters()]
    before_critic = [p.detach().clone() for p in agent.critic.parameters()]
    rollout = [[] for _ in range(7)]
    for t in range(4):
        obs = torch.randn(2, 468, device=device); privileged = torch.randn(2, 727, device=device)
        with torch.no_grad():
            dist = agent.distribution(obs); action = dist.sample()
            value = agent.critic(privileged).squeeze(-1)
            lp = dist.log_prob(action).sum(-1)
        for bucket, item in zip(rollout, (obs, privileged, action, lp, value,
                torch.tensor([.1, -.2], device=device), torch.tensor([t == 3, False], device=device))):
            bucket.append(item)
    metrics = ppo_update(agent, optimizer, rollout, torch.zeros(2, device=device), cfg)
    assert all(np.isfinite(v) for v in metrics.values())
    assert any(not torch.equal(a, b) for a, b in zip(before_actor, agent.actor.parameters()))
    assert any(not torch.equal(a, b) for a, b in zip(before_critic, agent.critic.parameters()))


def test_training_cli_defaults_to_cuda_without_device_argument(monkeypatch):
    from pathlib import Path
    from acp_stairs import genesis_train
    captured = {}
    monkeypatch.setattr("sys.argv", ["train.py", "--num-envs", "1", "--iterations", "1"])
    monkeypatch.setattr(genesis_train, "prepare", lambda *args: None)
    def fake_train(config, reference, resume):
        captured.update(config)
    monkeypatch.setattr(genesis_train, "train", fake_train)
    genesis_train.main()
    assert captured["device"] == "cuda:0"
    assert captured["num_envs"] == captured["iterations"] == 1
    assert Path(captured["readable_mimic_root"]).is_absolute()
    assert Path(captured["asset_path"]).is_absolute()
