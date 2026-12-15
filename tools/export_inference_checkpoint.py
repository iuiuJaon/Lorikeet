import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lorikeet.diagnostics import PublicArgumentParser, run_cli


def _main():
    parser = PublicArgumentParser(description='Export tensor-only inference weights from a trusted model-state file.')
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', required=True, help='Write a .pt file outside the source repository.')
    parser.add_argument('--trust-checkpoint', action='store_true', help='Allow trusted pickle metadata.')
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    root = Path(__file__).resolve().parents[1]
    if destination == root or root in destination.parents:
        raise ValueError('Export model weights outside the source repository.')
    if destination.suffix != '.pt':
        raise ValueError('The output must use the .pt extension.')
    if destination.exists():
        raise FileExistsError('The destination already exists.')
    import torch
    from lorikeet.checkpoint import read_checkpoint

    weights = read_checkpoint(args.input, args.trust_checkpoint)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.tmp')
    if temporary.exists():
        raise FileExistsError('The temporary destination already exists.')
    torch.save({k: v.detach().cpu().clone() for k, v in weights.items()}, temporary)
    temporary.replace(destination)
    print(json.dumps({'status': 'export_complete', 'tensors': len(weights)}))


def main():
    return run_cli(_main)


if __name__ == '__main__':
    raise SystemExit(main())
