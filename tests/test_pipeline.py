import json
import numpy as np
import pytest

from acp_stairs.scene import ROOT, build_scene, load_model, scan, settings
from acp_stairs.motion import fixture, load_clip, upcoming_targets


def test_geometric_contact_foot_tolerance_does_not_change_other_labels():
    import mujoco
    from acp_stairs.motion import geometric_contacts

    bodies = "".join(
        f'<body name="{name}" pos="{index} 0 0.027">'
        '<geom type="sphere" size="0.01"/></body>'
        for index, name in enumerate(settings()["bodies"].values())
    )
    model = mujoco.MjModel.from_xml_string(
        '<mujoco><worldbody><geom type="plane" size="20 20 .1"/>'
        f'{bodies}</worldbody></mujoco>'
    )
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    baseline, _ = geometric_contacts(model, data)
    adjusted, points = geometric_contacts(model, data, foot_tolerance=.02)
    assert not baseline.any()
    assert adjusted.tolist() == [True, True] + [False] * 7
    np.testing.assert_allclose(points[:2, 2], 0., atol=1e-12)


def test_upcoming_horizon_and_invalid_mask():
    flags = np.zeros((6, 9), dtype=bool); flags[3, 0] = True
    positions = np.zeros((6, 9, 3)); positions[3, 0] = [1, 2, 3]
    targets, valid = upcoming_targets(flags, positions, .5, horizon=1.)
    assert not valid[0, 0]
    np.testing.assert_array_equal(targets[1:4, 0], [[1, 2, 3]]*3)
    assert not valid[4:, :].any()
    assert not targets[:, 1:].any()


@pytest.fixture(scope="module")
def motion(tmp_path_factory):
    build_scene()
    path = tmp_path_factory.mktemp("motion") / "fixture.npz"
    fixture(path)
    return path


def test_scene_scan_and_physical_contacts(motion):
    import mujoco
    from acp_stairs.motion import geometric_contacts, measured_contacts
    model = load_model(); data = mujoco.MjData(model)
    assert model.nu == 23
    clip = load_clip(motion)
    data.qpos[:] = clip["qpos"][0]
    mujoco.mj_forward(model, data)
    assert geometric_contacts(model, data)[0][:2].all()
    s = settings()["stairs"]
    step_center = s["start_x"] + s["run"]/2
    data.qpos[0] = step_center
    mujoco.mj_forward(model, data)
    points = scan(model, data)
    nearest = np.argmin(np.linalg.norm(points[:, :2]-[step_center, 0], axis=1))
    assert points[nearest, 2] == pytest.approx(s["rise"])
    data.qpos[:] = clip["qpos"][0]; data.qpos[2] += 2
    mujoco.mj_forward(model, data)
    assert not geometric_contacts(model, data)[0].any()
    assert not measured_contacts(model, data).any()


def test_reject_wrong_scene(motion, tmp_path):
    with np.load(motion, allow_pickle=False) as data:
        values = dict(data)
    meta = json.loads(str(values["metadata"])); meta["scene_sha256"] = "wrong"
    values["metadata"] = json.dumps(meta)
    path = tmp_path / "bad.npz"; np.savez(path, **values)
    with pytest.raises(ValueError, match="Scene changed"):
        load_clip(path)


def test_bvh_fk_rotation(tmp_path):
    from acp_stairs.bvh import read_bvh
    path = tmp_path / "rotate.bvh"
    path.write_text("""HIERARCHY
ROOT Hips
{
OFFSET 0 0 0
CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
JOINT Hand
{
OFFSET 1 0 0
CHANNELS 0
End Site
{
OFFSET 1 0 0
}
}
}
MOTION
Frames: 1
Frame Time: 0.02
1 2 3 90 0 0
""")
    nodes, points, dt = read_bvh(path)
    np.testing.assert_allclose(points[0, 1], [1, 3, 3], atol=1e-8)
    np.testing.assert_allclose(points[0, 2], [1, 4, 3], atol=1e-8)
    assert dt == .02


def test_static_bvh_retarget_roundtrip(motion, tmp_path):
    import mujoco
    from acp_stairs.retarget import ALIASES, retarget_bvh
    from acp_stairs.scene import body_ids
    model = load_model(); data = mujoco.MjData(model)
    data.qpos[:] = load_clip(motion)["qpos"][0]
    mujoco.mj_forward(model, data)
    bodies = data.xpos[body_ids(model)].copy()
    root = bodies[-1]
    def source_units(v): return v[[1, 2, 0]]*100
    lines = ["HIERARCHY", "ROOT Hips", "{", "OFFSET 0 0 0",
             "CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation"]
    for name, point in zip(list(ALIASES.values())[:-1], bodies[:-1]):
        x, y, z = source_units(point-root)
        lines += [f"JOINT {name}", "{", f"OFFSET {x} {y} {z}", "CHANNELS 0", "}"]
    x, y, z = source_units(root)
    lines += ["}", "MOTION", "Frames: 4", "Frame Time: 0.02"]
    lines += [f"{x} {y} {z} 0 0 0"]*4
    source = tmp_path / "static.bvh"; source.write_text("\n".join(lines))
    out = tmp_path / "retarget.npz"
    meta = retarget_bvh(source, out)
    assert meta["mean_landmark_error_m"] < .01
    assert np.isfinite(load_clip(out)["qpos"]).all()


def test_csv_quaternion_yaw_and_joint_preservation(tmp_path):
    from acp_stairs.csvplay import read_csv
    path = tmp_path / "motion.csv"
    raw = np.zeros((2, 36)); raw[:, 6] = 1
    raw[:, :3] = [1, 2, 3]; raw[:, 7:] = np.arange(29)*.01
    np.savetxt(path, raw, delimiter=",")
    q = read_csv(path)
    np.testing.assert_allclose(q[:, :3], [[-1, -2, 3]]*2, atol=1e-8)
    np.testing.assert_allclose(q[:, 7:], raw[:, 7:])
    np.testing.assert_allclose(abs(q[:, 6]), 1, atol=1e-8)
    raw[:, 3:7] = 0; np.savetxt(path, raw, delimiter=",")
    with pytest.raises(ValueError, match="Zero root quaternion"):
        read_csv(path)
