"""Launch the original grouped-video training adapter on an accepted portable dataset."""
from pathlib import Path
import runpy
import sys

from prepare_aod4 import checked_loader, require, TOOLS, verify_relocated


def main():
    loader = checked_loader()
    args = sys.argv[1:]
    require(args.count("--split_file") == 1, "Pass one reconstructed split manifest")
    manifest = Path(args[args.index("--split_file") + 1]).resolve()
    doc = loader.read(manifest)
    verify_relocated(Path(doc["dataset_root"]))
    target = TOOLS / "run_video_grouped.py"
    sys.argv = [str(target)] + args
    runpy.run_path(str(target), run_name="__main__")


if __name__ == "__main__":
    main()
