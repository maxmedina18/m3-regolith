"""Build the bounded Apollo–RELAB pilot; no downloads or live uploads."""
import argparse
import json
from pathlib import Path

from lunar_m3.zooniverse.relab_batch import build_batch, validate_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--config', type=Path, default=Path('configs/zooniverse_relab_pilot.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    if Path.cwd() != repo:
        parser.error('Run from the repository root; the reused November 23 scripts require it.')
    if args.validate_only:
        result = validate_batch(args.output)
    else:
        result = build_batch(repo, args.output, args.config, args.count)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
