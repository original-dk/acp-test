from types import SimpleNamespace

import pytest
import torch

from acp_stairs.curriculum import PhaseCurriculum
from acp_stairs.genesis_env import GenesisTracker


def test_curriculum_counts_entire_batch_not_lucky_suffix():
    curriculum = PhaseCurriculum(.9, minimum_episodes=4096)
    # The last 20 could all be successful, but the batch is only 20/4096.
    curriculum.observe(20, 4096)
    assert curriculum.success_rate == pytest.approx(20/4096)
    assert not curriculum.advance(all_environments_observed=True)
    # The actual reported 95.5% success must not pass a 99% threshold.
    curriculum.observe(3242, 3396)
    assert not curriculum.advance(all_environments_observed=True)


def test_curriculum_advances_once_then_needs_new_evidence():
    curriculum = PhaseCurriculum(.9, 4096)
    curriculum.observe(4096, 4096)
    assert not curriculum.advance(all_environments_observed=False)
    assert curriculum.advance(all_environments_observed=True)
    assert curriculum.phase == pytest.approx(.85)
    assert curriculum.generation == 1
    assert curriculum.episodes == 0
    assert not curriculum.advance(all_environments_observed=True)


def test_old_phase_successes_do_not_promote_new_phase():
    env = GenesisTracker.__new__(GenesisTracker)
    env.curriculum = PhaseCurriculum(.9, 4)
    env.curriculum.set_phase(.85)
    env.episode_generation = torch.tensor([0, 0, 1, 1])
    env.curriculum_seen = torch.zeros(4, dtype=torch.bool)
    eligible = env.record_completed(torch.arange(4), torch.tensor([True, True, False, False]))
    assert eligible.tolist() == [False, False, True, True]
    assert env.curriculum.episodes == 2
    assert env.curriculum.successes == 0
    assert env.curriculum_seen.tolist() == [False, False, True, True]
    assert not env.advance_curriculum()["curriculum_promoted"]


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


def test_reset_records_actual_controller_target_as_previous_action():
    env = GenesisTracker.__new__(GenesisTracker)
    env.curriculum = PhaseCurriculum(.9, 2)
    env.device = torch.device("cpu")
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
