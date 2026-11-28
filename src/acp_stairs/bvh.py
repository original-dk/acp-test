"""Small BVH FK reader. FBX must first be exported to BVH using Blender."""
import re
import numpy as np
from scipy.spatial.transform import Rotation


def read_bvh(path):
    text = path.read_text(encoding="utf-8-sig")
    hierarchy, motion = text.split("MOTION", 1)
    tokens = iter(re.findall(r"[{}]|[^\s{}]+", hierarchy))
    nodes = []
    channel_count = 0

    def node(parent, name):
        nonlocal channel_count
        i = len(nodes)
        n = dict(name=name, parent=parent, offset=np.zeros(3), channels=[], start=channel_count)
        nodes.append(n)
        if next(tokens) != "{":
            raise ValueError("Malformed BVH hierarchy")
        for token in tokens:
            if token == "}":
                return
            if token == "OFFSET":
                n["offset"] = np.array([float(next(tokens)) for _ in range(3)])
            elif token == "CHANNELS":
                count = int(next(tokens)); n["start"] = channel_count
                n["channels"] = [next(tokens) for _ in range(count)]
                channel_count += count
            elif token == "JOINT":
                node(i, next(tokens))
            elif token == "End":
                next(tokens)  # Site
                node(i, name + "_End")
            else:
                raise ValueError(f"Unexpected BVH token {token}")
    if next(tokens) != "HIERARCHY" or next(tokens) != "ROOT":
        raise ValueError("Expected HIERARCHY ROOT")
    node(-1, next(tokens))
    lines = motion.strip().splitlines()
    frames = int(lines[0].split(":")[1])
    dt = float(lines[1].split(":")[1])
    values = np.fromstring(" ".join(lines[2:]), sep=" ").reshape(frames, channel_count)
    positions = np.empty((frames, len(nodes), 3))
    rotations = np.empty((frames, len(nodes), 3, 3))
    for t in range(frames):
        for i, n in enumerate(nodes):
            p = n["offset"].copy(); r = np.eye(3)
            for c, value in zip(n["channels"], values[t, n["start"]:]):
                axis = "XYZ".index(c[0].upper())
                if c.lower().endswith("position"):
                    p[axis] += value
                else:
                    v = np.zeros(3); v[axis] = np.deg2rad(value)
                    r = r @ Rotation.from_rotvec(v).as_matrix()
            parent = n["parent"]
            if parent < 0:
                positions[t, i], rotations[t, i] = p, r
            else:
                positions[t, i] = positions[t, parent] + rotations[t, parent] @ p
                rotations[t, i] = rotations[t, parent] @ r
    return nodes, positions, dt
