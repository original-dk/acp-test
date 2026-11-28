import argparse
import json
from pathlib import Path

from .scene import ROOT


def main():
    parser = argparse.ArgumentParser(description="ACP Stage-1 MuJoCo stairs prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    sub.add_parser("scene")
    csvplay = sub.add_parser("play-csv", help="Play original G1 xyz/xyzw/29-joint CSV with stairs")
    csvplay.add_argument("motion")
    csvplay.add_argument("--fps", type=float, default=30.)
    csvplay.add_argument("--yaw", type=float, default=180.)
    csvplay.add_argument("--loop", action="store_true")
    csvplay.add_argument("--video")
    csvplay.add_argument("--headless", action="store_true")
    fixture = sub.add_parser("fixture", help="Generate synthetic STANDING debug fixture, not stair motion")
    fixture.add_argument("--output", default=str(ROOT / "data/processed/standing_fixture.npz"))
    retarget = sub.add_parser("retarget", help="Experimental BVH position IK")
    retarget.add_argument("input", type=Path)
    retarget.add_argument("--output", default=str(ROOT / "data/processed/stairs.npz"))
    retarget.add_argument("--scale", type=float, default=.01, help="BVH source units to metres")
    retarget.add_argument("--yaw", type=float, default=0, help="Alignment yaw in degrees")
    retarget.add_argument("--offset", type=float, nargs=3, default=[0., 0., 0.])
    pack = sub.add_parser("pack", help="Label an external G1 qpos NPZ (qpos, fps), already scene-aligned")
    pack.add_argument("input", type=Path); pack.add_argument("--output", required=True)
    train = sub.add_parser("train")
    train.add_argument("--motion", required=True)
    train.add_argument("--config", default=str(ROOT / "configs/stage1.yaml"))
    train.add_argument("--iterations", type=int); train.add_argument("--num-envs", type=int)
    train.add_argument("--allow-synthetic", action="store_true")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("checkpoint"); evaluate.add_argument("--episodes", type=int, default=5)
    evaluate.add_argument("--video")
    preview = sub.add_parser("preview")
    preview.add_argument("motion"); preview.add_argument("--video")
    args = parser.parse_args()
    if args.command == "play-csv":
        from .csvplay import play_csv
        play_csv(args.motion, args.fps, args.loop, args.video, args.headless, args.yaw)
    elif args.command == "doctor":
        import platform
        import mujoco
        import torch
        from .scene import load_model
        model = load_model()
        print(json.dumps(dict(python=platform.python_version(), mujoco=mujoco.__version__,
                              torch=torch.__version__, cuda=torch.cuda.is_available(),
                              actuators=model.nu, nq=model.nq, nv=model.nv), indent=2))
    elif args.command == "scene":
        from .scene import build_scene
        print(build_scene())
    elif args.command == "fixture":
        from .motion import fixture
        print(json.dumps(fixture(args.output), indent=2))
    elif args.command == "retarget":
        from .retarget import retarget_bvh
        if args.input.suffix.lower() != ".bvh":
            parser.error("Expected BVH. Export FBX via Blender first; see README.md.")
        print(json.dumps(retarget_bvh(args.input, args.output, args.scale, args.yaw, args.offset), indent=2))
    elif args.command == "pack":
        import numpy as np
        from .motion import pack
        with np.load(args.input, allow_pickle=False) as z:
            print(json.dumps(pack(z["qpos"], float(z["fps"]), args.output, args.input), indent=2))
    elif args.command == "train":
        from .ppo import train
        train(args.motion, args.config, args.iterations, args.num_envs, args.allow_synthetic)
    elif args.command == "evaluate":
        from .evaluate import evaluate
        if args.episodes < 1: parser.error("episodes must be positive")
        print(json.dumps(evaluate(args.checkpoint, args.episodes, args.video), indent=2))
    elif args.command == "preview":
        from .evaluate import preview_reference
        preview_reference(args.motion, args.video)


if __name__ == "__main__":
    main()
