"""Package this project and its one input CSV, never readable-mimic/data."""
import argparse
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    files = [ROOT / n for n in ("pyproject.toml", "uv.lock", ".python-version", "README.md", "prepare.py", "train.py", "evaluate.py", "play.py", "diagnose.py", "replay_update.py")]
    for folder in ("src", "configs", "tests", "scripts", "docs"):
        files += [p for p in (ROOT / folder).rglob("*")
                  if p.is_file() and p.suffix in (".py", ".yaml", ".toml", ".lock", ".md")
                  and not any(part in (".venv", "__pycache__") for part in p.parts)]
    files += [ROOT / "data/raw/CMU__83__83_35_stageii.csv"]
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        if not checkpoint.is_relative_to(ROOT / "output"):
            parser.error("checkpoint must be inside this project's output directory")
        files += [checkpoint, checkpoint.with_name("manifest.json")]
    destination = ROOT / "output/acp-stairs-genesis-server.tar.gz"
    destination.parent.mkdir(exist_ok=True)
    with tarfile.open(destination, "w:gz") as archive:
        for file in sorted(set(files)):
            archive.add(file, arcname=Path("acp-stairs") / file.relative_to(ROOT), recursive=False)
    print(destination)
    print(f"{len(set(files))} files; {destination.stat().st_size:,} bytes; no external data copied")


if __name__ == "__main__": main()
