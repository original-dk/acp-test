"""Batched Genesis ACP Stage-1 environment: reference-free Actor observations."""
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

from .genesis_data import matches_reference_digest
from .curriculum import EpisodePhaseCurriculum
from .scene import ROOT, settings
from .torch_geometry import height_field, local, quat_matrix, yaw_matrix


class GenesisTracker:
    actor_dim = 468
    critic_dim = 353

    def __init__(self, config, reference, render=False):
        import genesis as gs
        self.gs = gs; self.config = config
        self.critic_dim = config.get("critic_dim", 353)
        if self.critic_dim not in (353, 727):
            raise ValueError("Expected 353 critic features (727 only for legacy diagnostic probes)")
        self.action_clip = float(config.get("action_clip", 10.))
        self.observation_clip = float(config.get("observation_clip", 100.))
        self.base_position_weight = float(config.get("base_position_weight", 3.))
        self.landing_weight = float(config.get("landing_weight", 0.))
        if not np.isfinite(self.base_position_weight) or self.base_position_weight < 0:
            raise ValueError("base_position_weight must be finite and nonnegative")
        if not np.isfinite(self.landing_weight) or self.landing_weight < 0:
            raise ValueError("landing_weight must be finite and nonnegative")
        if self.action_clip <= 0 or self.observation_clip <= 0:
            raise ValueError("Action and observation bounds must be positive")
        if config.get("noise", False):
            raise NotImplementedError("Observation/domain randomization is not implemented in this experiment")
        self.device = torch.device(config["device"])
        if self.device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable. Install CUDA-enabled PyTorch and verify nvidia-smi.")
            torch.cuda.set_device(self.device)
        self.num_envs = config["num_envs"]
        torch.set_num_threads(config["num_threads"])
        if not gs._initialized:
            gs.init(backend=gs.cuda if self.device.type == "cuda" else gs.cpu,
                    seed=config["seed"], precision="32", logging_level="warning")
        if gs.device != self.device:
            raise ValueError(f"Genesis device {gs.device} differs from policy device {self.device}")
        sys.path.insert(0, str(Path(config["readable_mimic_root"]) / "src"))
        from readable_mimic.g1.g1_constants import SPEC, motor_of
        self.robot_spec = SPEC
        with np.load(reference, allow_pickle=False) as z:
            self.meta = json.loads(str(z["metadata"]))
            self.ref = {k: torch.as_tensor(z[k], device=self.device, dtype=torch.float32)
                        for k in z.files if k != "metadata"}
        if not matches_reference_digest(config["asset_path"], self.meta["asset_sha256"]):
            raise ValueError("Reference robot asset hash mismatch")
        motion_source = Path(config["motion_path"])
        if not motion_source.is_absolute(): motion_source = ROOT / motion_source
        if not matches_reference_digest(motion_source, self.meta["source_sha256"]):
            raise ValueError("Motion source changed; re-run genesis-prepare")
        if self.meta["stairs"] != settings()["stairs"]:
            raise ValueError("Reference terrain mismatch; re-run genesis-prepare")
        if self.meta["max_penetration_m"] > config["max_reference_penetration"]:
            raise ValueError("Reference fails penetration QA")
        self.stairs = self.meta["stairs"]
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=.005, substeps=1),
            rigid_options=gs.options.RigidOptions(
                constraint_solver=gs.constraint_solver.Newton,
                integrator=gs.integrator.approximate_implicitfast,
                friction_cone=gs.friction_cone.pyramidal,
                iterations=20, ls_iterations=20, tolerance=1e-8,
                enable_self_collision=False, enable_adjacent_collision=False,
                enable_mujoco_compatibility=True, use_hibernation=False),
            profiling_options=gs.options.ProfilingOptions(show_FPS=False),
            show_viewer=False,
        )
        self.scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(friction=.8))
        for i in range(self.stairs["count"]):
            s = self.stairs
            depth = s["run"]+(s["landing"] if i == s["count"]-1 else 0)
            h = (i+1)*s["rise"]
            self.scene.add_entity(gs.morphs.Box(
                pos=(s["start_x"]+i*s["run"]+depth/2, 0, h/2),
                size=(depth, s["width"], h), fixed=True), material=gs.materials.Rigid(friction=.8))
        self.robot = self.scene.add_entity(gs.morphs.MJCF(file=str(Path(config["asset_path"]).resolve()), align=False))
        self.camera = self.scene.add_camera(res=(960, 640), pos=(3.8, -4., 2.5), lookat=(1.2, 0., .7), GUI=False) if render else None
        print(f"Building Genesis scene: {self.num_envs} environments on {self.device}", flush=True)
        self.scene.build(n_envs=self.num_envs, env_spacing=(0., 0.))
        self.names = self.meta["joint_names"]
        if list(SPEC.joint_names) != self.names:
            raise ValueError("readable-mimic source joint order differs from prepared reference")
        self.dofs = [self.robot.get_joint(n).dofs_idx_local[0] for n in self.names]
        self.qindices = [self.robot.get_joint(n).qs_idx_local[0] for n in self.names]
        free = [j for j in self.robot.joints if j.type == gs.JOINT_TYPE.FREE]
        if len(free) != 1: raise ValueError("Expected one floating root")
        self.base_dofs, self.base_qindices = free[0].dofs_idx_local, free[0].qs_idx_local
        self.active = self.meta["active_indices"]
        self.wrists = self.meta["wrist_indices"]
        self.default = self.tensor(SPEC.default_joint_pos_list())
        self.kp = self.tensor([SPEC.joint_stiffness[n] for n in self.names])
        self.kd = self.tensor([SPEC.joint_damping[n] for n in self.names])
        self.effort = self.tensor([SPEC.joint_effort_limit[n] for n in self.names])
        self.speed_limits = self.tensor([motor_of(n)[1] for n in self.names])[self.active]
        self.robot.set_dofs_kp(self.kp, self.dofs)
        self.robot.set_dofs_kv(self.kd, self.dofs)
        self.robot.set_dofs_force_range(-self.effort, self.effort, self.dofs)
        self.robot.set_dofs_armature(self.tensor([SPEC.joint_armature[n] for n in self.names]), self.dofs)
        self.robot.set_friction(.8)
        self.body_indices = [self.robot.get_link(n).idx_local for n in settings()["bodies"].values()]
        # The same closest-ancestor contact ownership as offline MuJoCo geometric labels.
        mj = mujoco.MjModel.from_xml_path(config["asset_path"])
        targets = list(settings()["bodies"].values())
        ownership = torch.zeros((9, self.robot.n_links), device=self.device)
        for link in self.robot.links:
            bid = mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_BODY, link.name)
            while bid > 0:
                name = mj.body(bid).name
                if name in targets:
                    ownership[targets.index(name), link.idx_local] = 1
                    break
                bid = int(mj.body_parentid[bid])
        self.contact_ownership = ownership
        jointids = [mj.joint(n).id for n in self.names]
        self.joint_bounds = self.tensor(mj.jnt_range[jointids])
        bounds = self.joint_bounds[self.active]
        self.soft_mid = bounds.mean(-1); self.soft_half = (bounds[:, 1]-bounds[:, 0])*.45
        self.all_indices = torch.arange(self.num_envs, device=self.device)
        self.index = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.history = torch.zeros(self.num_envs, 5, 75, device=self.device)
        self.previous = torch.zeros(self.num_envs, 23, device=self.device)
        self.before_previous = self.previous.clone()
        self.last_body = torch.zeros(self.num_envs, 9, 3, device=self.device)
        self.last_body_velocity = self.last_body.clone()
        self.age = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.lookahead = torch.zeros_like(self.index)
        self.curriculum = EpisodePhaseCurriculum(self.num_envs, config["initial_phase"], self.device,
                                                 config.get("curriculum_phase_step", .05))
        self.start_index = torch.zeros_like(self.index)
        self.episode_return = torch.zeros(self.num_envs, device=self.device)
        self.reset(self.all_indices)
        fk_error = (self.robot.get_links_pos(self.body_indices)-self.ref["body_positions"][self.index]).abs().max().item()
        if fk_error > 1e-4:
            raise ValueError(f"Genesis/MuJoCo reset FK mismatch: {fk_error:.6f}m")
        print(f"Reset FK validated: max error {fk_error:.3g}m", flush=True)

    def tensor(self, x):
        return torch.as_tensor(x, dtype=torch.float32, device=self.device)

    def feet_on_top_tread(self, feet):
        stairs = self.stairs
        x0 = stairs["start_x"] + (stairs["count"]-1)*stairs["run"]
        x1 = x0 + stairs["run"] + stairs["landing"]
        x, y, z = feet.unbind(-1)
        return (x >= x0) & (x <= x1) & (y.abs() <= stairs["width"]/2) & (z >= stairs["count"]*stairs["rise"])

    def top_tread_contact(self, ids, measured_contacts):
        feet = self.robot.get_links_pos(self.body_indices)[ids, :2]
        return (self.feet_on_top_tread(feet) & measured_contacts[ids, :2].bool()).all(-1)

    @property
    def phase(self):
        return self.curriculum.phases.mean().item()

    @phase.setter
    def phase(self, value):
        self.curriculum.phases.fill_(value)
        self.curriculum.best = float(value)

    def advance_curriculum(self):
        return self.curriculum.report()

    def record_completed(self, ids, successes):
        # .99 is trajectory progress, NOT an aggregate success-rate threshold.
        progress = self.index[ids].float()/(len(self.ref["qpos"])-1)
        self.curriculum.observe(ids, progress, ~successes)
        return torch.ones(len(ids), dtype=torch.bool, device=self.device)

    def state(self):
        return (self.robot.get_pos(), self.robot.get_quat(), self.robot.get_vel(), self.robot.get_ang(),
                self.robot.get_dofs_position(self.dofs), self.robot.get_dofs_velocity(self.dofs))

    def reset(self, ids, phase=None):
        if len(ids) == 0:
            self.last_reset_report = {}
            return
        start_phase = self.curriculum.phases[ids] if phase is None else torch.full_like(self.curriculum.phases[ids], phase)
        self.index[ids] = (start_phase*(len(self.ref["qpos"])-1)).long()
        self.index[ids] = self.index[ids].clamp(0, len(self.ref["qpos"])-2)
        self.start_index[ids] = self.index[ids]
        ref = self.ref["qpos"][self.index[ids]]
        velocity = self.ref["qvel"][self.index[ids]]
        qpos = self.robot.get_qpos()[ids].clone()
        qpos[:, self.base_qindices] = ref[:, :7]
        qpos[:, self.qindices] = ref[:, 7:]
        self.robot.set_qpos(qpos, envs_idx=ids, zero_velocity=True)
        self.robot.set_dofs_velocity(velocity[:, :6], self.base_dofs, envs_idx=ids)
        self.robot.set_dofs_velocity(velocity[:, 6:], self.dofs, envs_idx=ids)
        self.robot.control_dofs_position(ref[:, 7:], self.dofs, envs_idx=ids)
        previous_action = (ref[:, 7:][:, self.active]-self.default[self.active])/.25
        self.previous[ids] = previous_action
        self.before_previous[ids] = previous_action
        self.age[ids] = 0; self.episode_return[ids] = 0
        self.lookahead[ids] = torch.randint(25, 76, (len(ids),), device=self.device)
        self.last_body[ids] = self.robot.get_links_pos(self.body_indices)[ids]
        self.last_body_velocity[ids] = 0
        state = self.state()
        if self.config.get("diagnostics", True):
            pos, quat, vel, ang, q, dq = state
            expected_ang = (quat_matrix(ref[:, 3:7]) @ velocity[:, 3:6, None]).squeeze(-1)
            self.last_reset_report = dict(count=len(ids), frame_min=int(self.index[ids].min()),
                frame_max=int(self.index[ids].max()),
                position_error_max=(pos[ids]-ref[:, :3]).abs().max().item(),
                joint_error_max=(q[ids]-ref[:, 7:]).abs().max().item(),
                joint_velocity_error_max=(dq[ids]-velocity[:, 6:]).abs().max().item(),
                linear_velocity_error_max=(vel[ids]-velocity[:, :3]).abs().max().item(),
                angular_velocity_world_error_max=(ang[ids]-expected_ang).abs().max().item())
            if max(self.last_reset_report[k] for k in ("position_error_max", "joint_error_max", "joint_velocity_error_max")) > 1e-4:
                raise RuntimeError(f"Reset state does not match reference: {self.last_reset_report}")
        else:
            self.last_reset_report = {}
        prop = self.proprio(state)
        self.history[ids] = prop[ids, None].expand(-1, 5, -1)

    def proprio(self, state):
        pos, quat, vel, ang, q, dq = state
        r = quat_matrix(quat)
        local_ang = (r.transpose(-1, -2) @ ang[..., None]).squeeze(-1)
        gravity = -r[:, 2, :]
        return torch.cat((local_ang, gravity, q[:, self.active]-self.default[self.active],
                          dq[:, self.active], self.previous), -1)

    def scan(self, pos, yaw, nx, ny):
        x = torch.arange(nx, device=self.device)*.1-(nx-1)*.05
        y = torch.arange(ny, device=self.device)*.1-(ny-1)*.05
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        offsets = torch.stack((xx.flatten(), yy.flatten(), torch.zeros(nx*ny, device=self.device)), -1)
        world = offsets[None] @ yaw.transpose(-1, -2) + pos[:, None]
        world[..., 2] = height_field(world[..., :2], self.stairs)
        return world

    def observations(self):
        state = self.state(); pos, quat, vel, ang, q, dq = state
        yaw = yaw_matrix(quat); k = self.index
        points = self.scan(pos, yaw, 9, 7)
        heights = pos[:, 2, None]-points[..., 2]
        target = local(self.ref["contact_targets"][k], pos, yaw)
        target = torch.where(self.ref["target_valid"][k, :, None].bool(), target, 0)
        future = (k+self.lookahead).clamp_max(len(self.ref["qpos"])-1)
        reference_goal = self.ref["qpos"][future]
        goal = ((reference_goal[:, :3]-pos)[:, None] @ yaw).squeeze(1)
        xy = goal[:, :2] / goal[:, :2].norm(dim=-1, keepdim=True).clamp_min(.3)
        rel = yaw.transpose(-1, -2) @ yaw_matrix(reference_goal[:, 3:7])
        heading = torch.atan2(rel[:, 1, 0], rel[:, 0, 0])
        actor = torch.cat((self.history.flatten(1), heights, target.flatten(1), xy, heading[:, None]), -1)
        scan_points = self.scan(pos, yaw, 17, 11)
        bigscan = (pos[:, 2, None]-scan_points[..., 2]) if self.critic_dim == 353 else local(scan_points, pos, yaw)
        ref = self.ref["qpos"][k]; refv = self.ref["qvel"][k]
        refbody = local(self.ref["body_positions"][k], ref[:, :3], yaw_matrix(ref[:, 3:7]))
        ref_ang_world = (quat_matrix(ref[:, 3:7]) @ refv[:, 3:6, None]).squeeze(-1)
        refkin = torch.cat((refv[:, :3], ref_ang_world, ref[:, 7:][:, self.active], refv[:, 6:][:, self.active]), -1)
        critic = torch.cat((self.proprio(state), bigscan.flatten(1), vel, refkin,
                            refbody.flatten(1), self.ref["contact_flags"][k]), -1)
        if actor.shape[-1] != 468 or critic.shape[-1] != self.critic_dim:
            raise ValueError(f"Observation dimensions: {actor.shape}, {critic.shape}")
        if not torch.isfinite(actor).all() or not torch.isfinite(critic).all():
            raise FloatingPointError("Nonfinite observation before clipping; aborting corrupted rollout")
        self.observation_clip_fraction = (actor.abs() > self.observation_clip).float().mean(-1)
        return actor.clamp(-self.observation_clip, self.observation_clip), critic.clamp(-self.observation_clip, self.observation_clip)

    def project_action(self, proposed):
        """Map a raw Gaussian sample to the bounded command actually sent to PD."""
        bounded = proposed.clamp(-self.action_clip, self.action_clip)
        target = self.default[None].expand(self.num_envs, -1).clone()
        target[:, self.active] += .25*bounded
        target = target.clamp(self.joint_bounds[:, 0], self.joint_bounds[:, 1])
        applied = (target[:, self.active]-self.default[self.active])/.25
        return applied, target

    def check_physics(self):
        pos, quat, vel, ang, q, dq = self.state()
        values = torch.cat((pos, quat, vel, ang, q, dq), -1)
        invalid = ~torch.isfinite(values).all(-1)
        invalid |= (pos.abs().amax(-1) > 100) | (vel.abs().amax(-1) > 100)
        invalid |= (ang.abs().amax(-1) > 500) | (q.abs().amax(-1) > 20) | (dq.abs().amax(-1) > 200)
        if invalid.any():
            ids = invalid.nonzero().flatten()[:8].tolist()
            raise FloatingPointError(f"Physics state outside sanity bounds in envs {ids}; rollout not used for PPO")

    def reward(self, action, measured, applied, saturation):
        pos, quat, vel, ang, q, dq = self.state()
        ref = self.ref["qpos"][self.index]; refv = self.ref["qvel"][self.index]
        moving = (refv[:, :3].norm(dim=-1) > .1).float()
        angle = 2*torch.acos((quat*ref[:, 3:7]).sum(-1).abs().clamp(0, 1))
        error = (pos-ref[:, :3]).square().sum(-1)
        refang = (quat_matrix(ref[:, 3:7]) @ refv[:, 3:6, None]).squeeze(-1)
        bodies = self.robot.get_links_pos(self.body_indices)
        reflocal = local(self.ref["body_positions"][self.index], ref[:, :3], yaw_matrix(ref[:, 3:7]))
        actual_local = local(bodies, pos, yaw_matrix(quat))
        qerror = (q[:, self.active]-ref[:, 7:][:, self.active]+torch.pi) % (2*torch.pi)-torch.pi
        body_velocity = (bodies-self.last_body)/.02
        acceleration = ((body_velocity-self.last_body_velocity)/.02).norm(dim=-1).sum(-1)
        acceleration = torch.where(self.age >= 2, acceleration, 0)
        terms = dict(
            base_pos=self.base_position_weight*torch.exp(-moving*error/.25-angle.square()),
            base_vel=torch.exp(-(vel-refv[:, :3]).square().sum(-1)-(ang-refang).square().sum(-1)/9),
            joint_pos=2.5*torch.exp(-qerror.square().sum(-1)/4),
            joint_vel=.5*torch.exp(-(dq[:, self.active]-refv[:, 6:][:, self.active]).square().sum(-1)/100),
            contact_label=5*(measured*(2*self.ref["contact_flags"][self.index]-1)).mean(-1),
            contact_base=2*torch.exp(-(actual_local-reflocal).square().sum((1, 2))),
            contact_global=torch.exp(-moving*(bodies-self.ref["body_positions"][self.index]).square().sum((1, 2))),
            action_rate=-.1*(action-self.previous).square().sum(-1),
            action_rate_2nd=-.05*(action-2*self.previous+self.before_previous).square().sum(-1),
            joint_torque=-1e-5*applied,
            torque_limits=-1e-3*saturation,
            joint_limits=-10*(abs(q[:, self.active]-self.soft_mid)-self.soft_half).clamp_min(0).sum(-1).clamp_max(30),
            velocity_limits=-(abs(dq[:, self.active])-.9*self.speed_limits).clamp(0, 1).sum(-1),
            contact_acc=-.01*acceleration.clamp_max(1e4),
        )
        if self.landing_weight:
            reference_feet = self.ref["body_positions"][self.index, :2]
            stance = self.ref["contact_flags"][self.index, :2] * self.feet_on_top_tread(reference_feet)
            foot_error = (bodies[:, :2]-reference_feet).square().sum(-1)
            terms["contact_global_landing"] = self.landing_weight*(stance*torch.exp(-foot_error/.09)).mean(-1)
        self.last_body = bodies.clone(); self.last_body_velocity = body_velocity
        return .02*sum(terms.values()), terms, error.sqrt(), angle

    def step(self, action, autoreset=True):
        if action.shape != (self.num_envs, 23) or not torch.isfinite(action).all():
            raise ValueError("Invalid actions")
        proposed = action
        action, target = self.project_action(proposed)
        self.robot.control_dofs_position(target, self.dofs)
        measured = torch.zeros(self.num_envs, 9, device=self.device)
        applied = torch.zeros(self.num_envs, device=self.device); saturation = applied.clone()
        for _ in range(4):
            q = self.robot.get_dofs_position(self.dofs)
            dq = self.robot.get_dofs_velocity(self.dofs)
            raw = (self.kp*(target-q)-self.kd*dq)[:, self.active]
            saturation += (raw-raw.clamp(-self.effort[self.active], self.effort[self.active])).abs().sum(-1)/4
            self.scene.step()
            self.check_physics()
            torque = self.robot.get_dofs_control_force(self.dofs)[:, self.active]
            applied += torque.square().sum(-1)/4
            force = self.robot.get_links_net_contact_force()[..., 2].abs() @ self.contact_ownership.T
            measured = torch.maximum(measured, (force > 1.).float())
        self.index += 1; self.age += 1
        self.index.clamp_max_(len(self.ref["qpos"])-1)
        reward, terms, error, angle = self.reward(action, measured, applied, saturation)
        self.episode_return += reward
        pos, quat, *_ = self.state()
        position_failure = error > self.config["failure_position_error"]
        rotation_failure = angle > self.config["failure_rotation_error"]
        height_failure = pos[:, 2] < .15
        numerical_failure = ~torch.isfinite(pos).all(-1) | ~torch.isfinite(reward)
        failed = position_failure | rotation_failure | height_failure | numerical_failure
        complete = self.index.float()/(len(self.ref["qpos"])-1) >= .99
        done = failed | complete
        self.before_previous = self.previous.clone(); self.previous = action.clone()
        self.history = torch.roll(self.history, -1, dims=1)
        self.history[:, -1] = self.proprio(self.state())
        ids = done.nonzero().flatten()
        successes = (complete & ~failed)[ids]
        if self.config.get("require_top_tread", False) and len(ids):
            successes &= self.top_tread_contact(ids, measured)
        eligible = self.record_completed(ids, successes)
        info = dict(base_error_m=error.detach(), reward_terms={k: v.detach() for k, v in terms.items()},
                    success=successes.detach(), current_phase_episode=eligible.clone(),
                    episode_steps=self.age[ids].clone(), start_frame=self.start_index[ids].clone(),
                    position_failure=position_failure[ids], rotation_failure=rotation_failure[ids],
                    height_failure=height_failure[ids], numerical_failure=numerical_failure[ids],
                    episode_return=self.episode_return[ids].clone(),
                    completed_frames=self.index[ids].clone(), finished_env_ids=ids,
                    final_base_position=pos.clone(), measured_contacts=measured.clone(),
                    target_joint_position=target.clone(), applied_action=action.clone(),
                    terminal_rotation_error=angle.clone())
        info["proposed_action_max"] = proposed.abs().amax(-1)
        info["applied_action_max"] = action.abs().amax(-1)
        info["action_clip_fraction"] = ((proposed-action).abs() > 1e-5).float().mean(-1)
        if autoreset: self.reset(ids)
        observations = self.observations()
        info["observation_clip_fraction"] = self.observation_clip_fraction.clone()
        return observations, reward, done, info

    def close(self):
        self.gs.destroy()
