import hashlib
from types import SimpleNamespace

import pytest
import torch

from acp_stairs.curriculum import EpisodePhaseCurriculum
from acp_stairs.genesis_data import digest, matches_reference_digest
from acp_stairs.genesis_env import GenesisTracker


def test_reference_digest_accepts_legacy_windows_hash_on_linux(tmp_path):
    asset = tmp_path / "robot.xml"
    lf = b"<mujoco>\n</mujoco>\n"
    crlf = lf.replace(b"\n", b"\r\n")
    legacy = hashlib.sha256(crlf).hexdigest()
    asset.write_bytes(lf)
    canonical = digest(asset)
    assert matches_reference_digest(asset, legacy)
    asset.write_bytes(crlf)
    assert digest(asset) == canonical
    asset.write_bytes(lf.replace(b"mujoco", b"robot"))
    assert not matches_reference_digest(asset, legacy)


def test_episode_csi_uses_progress_not_population_success_rate():
    from acp_stairs.curriculum import EpisodePhaseCurriculum
    curriculum = EpisodePhaseCurriculum(4, .85, "cpu")
    reached = curriculum.observe(torch.arange(4), torch.tensor([.995, .8, .99, 1.]),
                                 torch.tensor([False, True, True, False]))
    assert reached.tolist() == [True, False, False, True]
    torch.testing.assert_close(curriculum.phases, torch.tensor([.8, .9, .9, .8]))
    report = curriculum.report()
    assert report["curriculum_advanced"] == 2 and report["curriculum_retreated"] == 2
    assert report["curriculum_promoted"]
    assert not curriculum.report()["curriculum_promoted"]


def test_csi_failure_recovers_easier_phase_and_clamps_boundaries():
    from acp_stairs.curriculum import EpisodePhaseCurriculum
    curriculum = EpisodePhaseCurriculum(2, .98, "cpu")
    curriculum.observe(torch.arange(2), torch.zeros(2), torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(curriculum.phases, torch.full((2,), .99))
    curriculum.phases.zero_()
    curriculum.observe(torch.arange(2), torch.ones(2), torch.zeros(2, dtype=torch.bool))
    assert not curriculum.phases.any()


def action_environment():
    env = GenesisTracker.__new__(GenesisTracker)
    env.num_envs = 2
    env.active = list(range(23))
    env.default = torch.zeros(29)
    env.joint_bounds = torch.tensor([[-1.5, 1.5]]*29)
    env.action_clip = 10.
    return env


def test_extreme_raw_actions_are_not_modified_and_pd_targets_are_bounded():
    env = action_environment()
    proposed = torch.full((2, 23), 1e12); proposed[1] *= -1
    original = proposed.clone()
    applied, target = env.project_action(proposed)
    torch.testing.assert_close(proposed, original)
    assert target.abs().max() <= 1.5
    assert applied.abs().max() <= 6.
    torch.testing.assert_close(.25*applied, target[:, env.active])


def test_frozen_unstable_action_feedback_stays_bounded():
    env = action_environment()
    previous = torch.ones(2, 23)
    before_previous = previous.clone()
    for _ in range(100):
        # A fixed policy with closed-loop gain > 1; no PPO updates are involved.
        action, target = env.project_action(2*previous)
        penalty = -.1*(action-previous).square().sum(-1)-.05*(action-2*previous+before_previous).square().sum(-1)
        assert torch.isfinite(penalty).all()
        assert action.abs().max() <= 6.
        assert penalty.abs().max() < 100.
        before_previous, previous = previous, action


def test_finite_but_corrupted_physics_is_rejected():
    env = action_environment()
    env.state = lambda: (torch.zeros(2, 3), torch.ones(2, 4), torch.zeros(2, 3),
                        torch.zeros(2, 3), torch.zeros(2, 29), torch.ones(2, 29)*1e8)
    with pytest.raises(FloatingPointError, match="sanity bounds"):
        env.check_physics()


def reward_environment():
    env = GenesisTracker.__new__(GenesisTracker)
    env.base_position_weight = 3.
    env.landing_weight = 0.
    env.active = list(range(23))
    env.index = torch.zeros(2, dtype=torch.long)
    qpos = torch.zeros(1, 36); qpos[:, 2:4] = 1
    qvel = torch.zeros(1, 35); qvel[:, 0] = .2
    bodies = torch.zeros(1, 9, 3)
    bodies[0, :, 0] = torch.linspace(-.3, .3, 9)
    bodies[0, :, 2] = .5
    flags = torch.zeros(1, 9); flags[:, :2] = 1
    env.ref = dict(qpos=qpos, qvel=qvel, body_positions=bodies, contact_flags=flags)
    env.actual_pos = qpos[:, :3].expand(2, -1).clone()
    env.actual_quat = qpos[:, 3:7].expand(2, -1).clone()
    env.actual_vel = qvel[:, :3].expand(2, -1).clone()
    env.actual_bodies = bodies.expand(2, -1, -1).clone()
    env.robot = SimpleNamespace(get_links_pos=lambda _: env.actual_bodies)
    env.body_indices = list(range(9))
    env.state = lambda: (env.actual_pos, env.actual_quat, env.actual_vel,
                        torch.zeros(2, 3), torch.zeros(2, 29), torch.zeros(2, 29))
    env.previous = torch.zeros(2, 23); env.before_previous = env.previous.clone()
    env.last_body = env.actual_bodies.clone(); env.last_body_velocity = torch.zeros_like(env.last_body)
    env.age = torch.zeros(2, dtype=torch.long)
    env.soft_mid = torch.zeros(23); env.soft_half = torch.ones(23)*10
    env.speed_limits = torch.ones(23)*50
    return env


def reward(env, flags=None):
    if flags is None: flags = env.ref["contact_flags"].expand(2, -1)
    return env.reward(torch.zeros(2, 23), flags, torch.zeros(2), torch.zeros(2))


def test_paper_reward_perfect_reference_and_step_units():
    env = reward_environment()
    total, terms, error, angle = reward(env)
    expected = .02*(3+1+2.5+.5+5*2/9+2+1)
    torch.testing.assert_close(total, torch.full((2,), expected))
    torch.testing.assert_close(total, .02*sum(terms.values()))
    assert not error.any() and not angle.any()
    env.actual_quat *= -1
    torch.testing.assert_close(reward(env)[0], total)


def test_extra_contact_is_penalized_and_moving_drift_reduces_reward():
    env = reward_environment()
    baseline = reward(env)[0]
    extra = env.ref["contact_flags"].expand(2, -1).clone(); extra[:, 4] = 1
    torch.testing.assert_close(baseline-reward(env, extra)[0], torch.full((2,), .02*5/9))
    env.actual_pos[:, 0] += .5; env.actual_bodies[:, :, 0] += .5
    drifted, terms, _, _ = reward(env)
    assert (drifted < baseline).all()
    assert (terms["base_pos"] < 3).all()
    torch.testing.assert_close(terms["contact_base"], torch.full((2,), 2.))


def test_top_tread_requires_position_inside_landing_and_above_surface():
    env = GenesisTracker.__new__(GenesisTracker)
    env.stairs = dict(start_x=1.36, count=3, run=.34, landing=.8, width=1.2, rise=.135)
    feet = torch.tensor([[1.91, 0., .45], [2.2, .7, .45], [2.2, 0., .30], [2.2, 0., .45]])
    assert env.feet_on_top_tread(feet).tolist() == [False, False, False, True]


def test_reset_records_actual_controller_target_as_previous_action():
    env = GenesisTracker.__new__(GenesisTracker)
    from acp_stairs.curriculum import EpisodePhaseCurriculum
    env.curriculum = EpisodePhaseCurriculum(2, .9, "cpu")
    env.device = torch.device("cpu")
    env.config = {"diagnostics": False}
    env.index = torch.zeros(2, dtype=torch.long)
    env.start_index = env.index.clone(); env.episode_generation = env.index.clone()
    qpos = torch.zeros(10, 36); qpos[:, 2:4] = 1; qpos[:, 7:] = .4
    env.ref = dict(qpos=qpos, qvel=torch.zeros(10, 35))
    env.active = list(range(23)); env.default = torch.ones(29)*.1
    env.qindices = list(range(7, 36)); env.base_qindices = list(range(7))
    env.base_dofs = list(range(6)); env.dofs = list(range(6, 35))
    env.previous = torch.zeros(2, 23); env.before_previous = env.previous.clone()
    env.age = env.index.clone(); env.lookahead = env.index.clone()
    env.episode_return = torch.zeros(2); env.history = torch.zeros(2, 5, 75)
    env.last_body = torch.zeros(2, 9, 3); env.last_body_velocity = env.last_body.clone()
    env.body_indices = list(range(9))
    actual = torch.zeros(2, 36)
    targets = torch.zeros(2, 29)
    def set_qpos(q, envs_idx, **kwargs): actual[envs_idx] = q
    def control(q, dofs, envs_idx): targets[envs_idx] = q
    env.robot = SimpleNamespace(get_qpos=lambda: actual, set_qpos=set_qpos,
        set_dofs_velocity=lambda *a, **kw: None, control_dofs_position=control,
        get_links_pos=lambda _: torch.zeros(2, 9, 3))
    env.state = lambda: (actual[:, :3], actual[:, 3:7], torch.zeros(2, 3), torch.zeros(2, 3),
                        actual[:, 7:], torch.zeros(2, 29))
    env.reset(torch.arange(2))
    reconstructed = env.default[env.active]+.25*env.previous
    torch.testing.assert_close(reconstructed, targets[:, env.active])
    torch.testing.assert_close(env.previous, env.before_previous)
    torch.testing.assert_close(env.history[:, :, -23:], env.previous[:, None].expand(-1, 5, -1))


def test_configurable_curriculum_step():
    curriculum = EpisodePhaseCurriculum(2, .85, "cpu", phase_step=.01)
    curriculum.observe(torch.arange(2), torch.tensor([1., .5]), torch.tensor([False, True]))
    torch.testing.assert_close(curriculum.phases, torch.tensor([.84, .86]))
    with pytest.raises(ValueError):
        EpisodePhaseCurriculum(2, .9, "cpu", phase_step=0)


def test_critic_scan_contains_187_heights_not_561_xyz_values():
    env = GenesisTracker.__new__(GenesisTracker)
    env.num_envs = 2; env.device = torch.device("cpu"); env.critic_dim = 353
    env.active = list(range(23)); env.default = torch.zeros(29)
    env.previous = torch.zeros(2, 23); env.history = torch.zeros(2, 5, 75)
    env.index = torch.zeros(2, dtype=torch.long); env.lookahead = torch.ones(2, dtype=torch.long)
    env.observation_clip = 100.
    env.stairs = dict(start_x=1., count=3, run=.3, rise=.1, width=1., landing=.5)
    qpos = torch.zeros(2, 36); qpos[:, 2:4] = 1.
    env.ref = dict(qpos=qpos, qvel=torch.zeros(2, 35), body_positions=torch.zeros(2, 9, 3),
                   contact_flags=torch.zeros(2, 9), contact_targets=torch.zeros(2, 9, 3),
                   target_valid=torch.ones(2, 9))
    env.state = lambda: (qpos[:, :3], qpos[:, 3:7], torch.zeros(2, 3), torch.zeros(2, 3),
                         qpos[:, 7:], torch.zeros(2, 29))
    actor, critic = env.observations()
    assert actor.shape == (2, 468) and critic.shape == (2, 353)
    torch.testing.assert_close(critic[:, 75:262], torch.ones(2, 187))
