from collections import deque
import mujoco
import numpy as np

from .motion import load_clip, measured_contacts
from .scene import body_ids, default_qpos, indices, load_model, scan, yaw_matrix


class TrackerEnv:
    """Single CPU environment. Actor 468; separate privileged reference critic."""
    actor_dim = 468

    def __init__(self, motion, seed=42):
        self.model = load_model()
        self.data = mujoco.MjData(self.model)
        self.clip = load_clip(motion)
        self.qa, self.va = indices(self.model)
        self.ids = body_ids(self.model)
        self.default = default_qpos(self.model)[self.qa]
        self.rng = np.random.default_rng(seed)
        self.phase = .9
        self.history = deque(maxlen=5)
        self.recent = deque(maxlen=20)
        self.previous = np.zeros(23)
        self.before_previous = np.zeros(23)
        self.previous_bodies = None
        self.previous_body_velocity = None
        actor, critic = self.reset()
        self.critic_dim = len(critic)

    def proprio(self):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY,
                                int(self.ids[-1]), velocity, 1)
        gravity = self.data.xmat[self.ids[-1]].reshape(3, 3).T @ np.array([0, 0, -1.])
        return np.r_[velocity[:3], gravity, self.data.qpos[self.qa]-self.default,
                     self.data.qvel[self.va], self.previous]

    def observations(self, reset_history=False):
        prop = self.proprio()
        if reset_history:
            self.history.clear()
            for _ in range(5):
                self.history.append(prop.copy())
        else:
            self.history.append(prop)
        d = self.data; k = self.index
        rot = yaw_matrix(d.qpos[3:7])
        target = (self.clip["contact_targets"][k] - d.qpos[:3]) @ rot
        target[~self.clip["target_valid"][k]] = 0
        local_scan = scan(self.model, d)
        heights = d.qpos[2] - local_scan[:, 2]
        future = min(k + self.lookahead, len(self.clip["qpos"])-1)
        goal = (self.clip["qpos"][future, :3] - d.qpos[:3]) @ rot
        xy = goal[:2] / max(.3, np.linalg.norm(goal[:2]))
        goal_rot = yaw_matrix(self.clip["qpos"][future, 3:7])
        relative = rot.T @ goal_rot
        heading = np.arctan2(relative[1, 0], relative[0, 0])
        actor = np.r_[np.asarray(self.history).ravel(), heights, target.ravel(), xy, heading]
        big_scan = (scan(self.model, d, 17, 11) - d.qpos[:3]) @ rot
        ref = self.clip["qpos"][k]; refv = self.clip["qvel"][k]
        refbody = (self.clip["body_positions"][k] - ref[:3]) @ yaw_matrix(ref[3:7])
        critic = np.r_[prop, big_scan.ravel(), d.qvel[:3], refv[:6],
                       ref[self.qa], refv[self.va], refbody.ravel(), self.clip["contact_flags"][k]]
        if actor.shape != (468,) or not np.isfinite(actor).all() or not np.isfinite(critic).all():
            raise ValueError("Invalid observations")
        return actor.astype(np.float32), critic.astype(np.float32)

    def reset(self, phase=None):
        mujoco.mj_resetData(self.model, self.data)
        chosen_phase = self.phase if phase is None else phase
        self.index = min(int(chosen_phase*(len(self.clip["qpos"])-1)), len(self.clip["qpos"])-2)
        self.start_index = self.index
        self.lookahead = int(self.rng.uniform(.5, 1.5)*50)
        self.data.qpos[:] = self.clip["qpos"][self.index]
        self.data.qvel[:] = self.clip["qvel"][self.index]
        self.data.ctrl[:] = self.default
        self.previous[:] = 0; self.before_previous[:] = 0
        self.previous_bodies = None; self.previous_body_velocity = None
        mujoco.mj_forward(self.model, self.data)
        return self.observations(reset_history=True)

    def reward(self, action, measured):
        d = self.data; k = self.index
        ref, refv = self.clip["qpos"][k], self.clip["qvel"][k]
        moving = float(np.linalg.norm(refv[:3]) > .1)
        angle = 2*np.arccos(np.clip(abs(np.dot(d.qpos[3:7], ref[3:7])), 0, 1))
        pos_error = np.sum((d.qpos[:3]-ref[:3])**2)
        body = d.xpos[self.ids]
        body_local = (body-d.qpos[:3]) @ yaw_matrix(d.qpos[3:7])
        refbody = self.clip["body_positions"][k]
        reflocal = (refbody-ref[:3]) @ yaw_matrix(ref[3:7])
        dq = (d.qpos[self.qa]-ref[self.qa]+np.pi) % (2*np.pi)-np.pi
        terms = {
            "base_pos": 3*np.exp(-moving*pos_error/.5**2-angle**2),
            "base_vel": np.exp(-np.sum((d.qvel[:3]-refv[:3])**2)-np.sum((d.qvel[3:6]-refv[3:6])**2)/9),
            "joint_pos": 2.5*np.exp(-np.sum(dq**2)/4),
            "joint_vel": .5*np.exp(-np.sum((d.qvel[self.va]-refv[self.va])**2)/100),
            "contact_label": 5*np.mean(measured*(2*self.clip["contact_flags"][k].astype(float)-1)),
            "contact_base": 2*np.exp(-np.sum((body_local-reflocal)**2)),
            "contact_global": np.exp(-moving*np.sum((body-refbody)**2)),
            "action_rate": -.1*np.sum((action-self.previous)**2),
            "action_rate_2nd": -.05*np.sum((action-2*self.previous+self.before_previous)**2),
            "torque": -1e-5*np.sum(d.actuator_force**2),
        }
        bounds = self.model.jnt_range[self.model.actuator_trnid[:, 0]]
        # 90% soft joint limits, chosen for this prototype.
        mid = bounds.mean(axis=1); half = np.diff(bounds, axis=1).ravel()*.45
        terms["joint_limits"] = -10*min(30., np.maximum(abs(d.qpos[self.qa]-mid)-half, 0).sum())
        if self.previous_bodies is not None:
            bv = (body-self.previous_bodies)/.02
            if self.previous_body_velocity is not None:
                terms["contact_acc"] = -.01*min(1e4, np.linalg.norm((bv-self.previous_body_velocity)/.02, axis=1).sum())
            self.previous_body_velocity = bv
        self.previous_bodies = body.copy()
        return .02*sum(terms.values()), dict(terms, base_error_m=float(np.sqrt(pos_error)))

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (23,) or not np.isfinite(action).all():
            raise ValueError("Action must be finite shape (23,)")
        self.data.ctrl[:] = self.default + .25*action
        contacts = np.zeros(9, dtype=bool)
        for _ in range(4):
            mujoco.mj_step(self.model, self.data)
            contacts |= measured_contacts(self.model, self.data)
        self.index += 1
        reward, info = self.reward(action, contacts)
        self.before_previous = self.previous.copy(); self.previous = action.copy()
        failed = (not np.isfinite(self.data.qpos).all() or info["base_error_m"] > .7
                  or self.data.qpos[2] < .15)
        complete = self.index >= len(self.clip["qpos"])-1
        done = failed or complete
        if done:
            info["success"] = bool(complete and not failed)
            info["phase"] = self.phase
            self.recent.append(info["success"])
            if len(self.recent) == 20 and np.mean(self.recent) >= .99:
                self.phase = max(0., self.phase-.05); self.recent.clear()
        return self.observations(), float(reward), bool(done), info
