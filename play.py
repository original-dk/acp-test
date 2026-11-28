"""Play the CSV reference with stairs in MuJoCo; this is kinematic playback."""
import argparse
from pathlib import Path

import yaml

from acp_stairs.csvplay import play_csv
from acp_stairs.scene import ROOT, build_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/genesis_stage1.yaml")
    parser.add_argument("--motion", type=Path)
    parser.add_argument("--video", help="Save an MP4 instead of opening a window")
    parser.add_argument("--headless", action="store_true", help="Validate all frames without opening a window")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    build_scene(ROOT / config["asset_path"])
    motion = args.motion if args.motion else ROOT / config["motion_path"]
    play_csv(motion, fps=config["source_fps"], yaw=config["motion_yaw"],
             loop=True, video=args.video, headless=args.headless)


if __name__ == "__main__":
    main()
