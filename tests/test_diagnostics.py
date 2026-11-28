import json
from types import SimpleNamespace

import torch

from acp_stairs.diagnostics import FlightRecorder
from acp_stairs.rsl_update import RslPPOUpdater


def test_anomaly_bundle_keeps_raw_storage_and_limits_capture_count(tmp_path):
    config = dict(hidden=[8], initial_std=.3, rollout_steps=1, epochs=1, minibatches=1,
        clip=.2, gamma=.99, gae_lambda=.95, value_coefficient=1., entropy_coefficient=.006,
        max_grad_norm=1., target_kl=.02, learning_rate=1e-5, diagnostic_max_bundles=1)
    updater = RslPPOUpdater(config, 2, "cpu")
    state = (torch.zeros(2, 468), torch.zeros(2, 353))
    with torch.no_grad():
        action = updater.act(state)
    updater.process_step(state, torch.zeros(2), torch.zeros(2, dtype=torch.bool))
    env = SimpleNamespace(num_envs=2, phase=.8, meta={},
                          curriculum=SimpleNamespace(phases=torch.full((2,), .8)))
    recorder = FlightRecorder(tmp_path, config)
    recorder.capture(1, "test", updater, env)
    saved = torch.load(tmp_path / "anomaly_000001_test.pt", weights_only=False)
    ids = saved["selected_rollout"]["env_ids"]
    torch.testing.assert_close(saved["selected_rollout"]["actions"][0], action[ids])
    recorder.capture(30, "test", updater, env)
    assert not (tmp_path / "anomaly_000030_test.pt").exists()
    recorder.close()


def test_disabled_recorder_creates_no_files(tmp_path):
    recorder = FlightRecorder(tmp_path, dict(diagnostics=False))
    recorder.record(None, None, None, None, None, None, None, None, None, None, None)
    recorder.close()
    assert not list(tmp_path.iterdir())
