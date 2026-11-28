from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def settings():
    return yaml.safe_load((ROOT / "configs/scene.yaml").read_text(encoding="utf-8"))


def build_scene():
    source = ROOT / "third_party/mujoco_menagerie/unitree_g1/g1.xml"
    if not source.exists():
        raise FileNotFoundError("G1 model missing. Run scripts/setup.ps1 first.")
    tree = ET.parse(source)
    root = tree.getroot()
    root.find("compiler").set("meshdir", (source.parent / "assets").as_posix())
    root.find("option").set("timestep", str(settings()["timestep"]))
    # Keep the physical 29-DOF model; constrain six wrist joints to zero.
    equality = ET.SubElement(root, "equality")
    wrists = [j.get("name") for j in root.findall(".//joint")
              if j.get("name") and "wrist" in j.get("name")]
    for name in wrists:
        ET.SubElement(equality, "joint", joint1=name, polycoef="0 0 0 0 0")
    for actuator in list(root.find("actuator")):
        if actuator.get("joint") in wrists:
            root.find("actuator").remove(actuator)
        else:
            # PD at 200 Hz. These gains are prototype choices, not paper values.
            name = actuator.get("joint")
            kp = 80 if "hip" in name or "knee" in name else 40
            actuator.set("kp", str(kp))
            actuator.set("kv", str(2.0 if kp == 80 else 1.0))
            actuator.attrib.pop("inheritrange", None)
    root.remove(root.find("keyframe"))
    world = root.find("worldbody")
    ET.SubElement(world, "light", pos="0 -2 5", dir="0 0 -1", directional="true")
    ET.SubElement(world, "geom", name="floor", type="plane", size="20 20 0.1",
                  rgba="0.3 0.35 0.4 1", friction="0.8 0.005 0.0001", group="0")
    s = settings()["stairs"]
    for i in range(s["count"]):
        depth = s["run"] + (s["landing"] if i == s["count"] - 1 else 0)
        height = (i + 1) * s["rise"]
        center = s["start_x"] + i * s["run"] + depth / 2
        ET.SubElement(world, "geom", name=f"step_{i}", type="box", group="0",
                      pos=f"{center} 0 {height / 2}",
                      size=f"{depth / 2} {s['width'] / 2} {height / 2}",
                      rgba=f"{0.45 + i * .06} 0.55 0.6 1", friction="0.8 0.005 0.0001")
    path = ROOT / "output/scene.xml"
    path.parent.mkdir(exist_ok=True)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    model = mujoco.MjModel.from_xml_path(str(path))
    if model.nu != 23:
        raise ValueError(f"Expected 23 actuators, got {model.nu}")
    return path


def load_model():
    path = ROOT / "output/scene.xml"
    if not path.exists():
        build_scene()
    return mujoco.MjModel.from_xml_path(str(path))


def indices(model):
    joints = model.actuator_trnid[:, 0]
    return model.jnt_qposadr[joints], model.jnt_dofadr[joints]


def default_qpos(model):
    q = model.qpos0.copy()
    for side in ("left", "right"):
        for part, angle in (("hip_pitch", -.15), ("knee", .3), ("ankle_pitch", -.15),
                            ("shoulder_roll", .15 if side == "left" else -.15), ("elbow", .8)):
            j = model.joint(f"{side}_{part}_joint").id
            q[model.jnt_qposadr[j]] = angle
    return q


def body_ids(model):
    return np.array([model.body(name).id for name in settings()["bodies"].values()])


def yaw_matrix(q):
    w, x, y, z = q
    yaw = np.arctan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def scan(model, data, nx=9, ny=7):
    """Exact terrain-only downward ray scan, yaw-aligned, 0.1 m spacing."""
    offsets = np.array([(x, y, 0.) for x in np.arange(nx)*.1 - (nx-1)*.05
                        for y in np.arange(ny)*.1 - (ny-1)*.05])
    points = offsets @ yaw_matrix(data.qpos[3:7]).T + data.qpos[:3]
    geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    gid = np.zeros(1, dtype=np.int32)
    for point in points:
        origin = np.array([point[0], point[1], 20.])
        distance = mujoco.mj_ray(model, data, origin, np.array([0., 0., -1.]), geomgroup, 1, -1, gid)
        point[2] = 20. - distance if distance >= 0 else np.nan
    return points
