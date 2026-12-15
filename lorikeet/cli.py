from argparse import BooleanOptionalAction
import json
import os
from pathlib import Path

from lorikeet.diagnostics import PublicArgumentParser, run_cli


def read_requests(path):
    from lorikeet.inputs import PATH_FIELDS, validate_request

    path = Path(path).resolve()
    requests = []
    ids = set()
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        request = json.loads(line)
        if not isinstance(request, dict):
            raise ValueError(f'Line {line_number} must contain a JSON object.')
        ident = request.get('id')
        if not isinstance(ident, str) or not ident or ident in ids:
            raise ValueError(f'Missing or duplicate sample id on line {line_number}.')
        parts = ident.split('/')
        if '\\' in ident or any(p in ('', '.', '..') for p in parts) or Path(ident).is_absolute():
            raise ValueError(f'Unsafe sample id on line {line_number}.')
        ids.add(ident)
        for key in PATH_FIELDS:
            if request.get(key):
                value = Path(request[key]).expanduser()
                request[key] = str(value if value.is_absolute() else path.parent / value)
        validate_request(request)
        requests.append(request)
    if not requests:
        raise ValueError('The manifest is empty.')
    if any(parent in ids for ident in ids for parent in str_parents(ident)):
        raise ValueError('Sample ids must not contain another sample id as a parent directory.')
    return requests


def str_parents(ident):
    return [str(p) for p in Path(ident).parents if str(p) != '.']


def parser():
    value = PublicArgumentParser(description='LorikeetV1 panorama inference. Model weights are supplied separately.')
    value.add_argument('--config', help='Inference configuration; defaults to the bundled configuration.')
    value.add_argument('--checkpoint', required=True, help='Stage II tensor checkpoint or model-state file.')
    value.add_argument('--output', required=True, help='Output directory.')
    value.add_argument('--task', choices=['stitch', 'sr', 'sr_erp', 'depth', 'depth_erp', 'normal', 'normal_erp',
                                        'instance', 'instance_erp', 'caption_erp', 'inpainting', 'outpainting', 'addition', 'erasure'])
    value.add_argument('--image', help='Full ERP image, or an already masked ERP for painting tasks.')
    for name in ('top', 'bottom', 'mask-top', 'mask-bottom'):
        value.add_argument('--' + name)
    value.add_argument('--prompt', help='Editing instruction or caption question.')
    value.add_argument('--baseline', type=float, help='Camera baseline in meters for paired partial views.')
    value.add_argument('--seed', type=int, default=42)
    value.add_argument('--steps', type=int, default=50)
    value.add_argument('--guidance', type=float, default=4.5)
    value.add_argument('--depth-ensemble', action=BooleanOptionalAction, default=True)
    value.add_argument('--sr-input', choices=['sharp', 'degraded'], default='sharp',
                       help='sharp applies the paper 2x degradation; degraded uses the input as provided.')
    value.add_argument('--caption-views', choices=['single', 'six'], default='single')
    value.add_argument('--max-new-tokens', type=int, default=256)
    value.add_argument('--manifest', help='JSONL requests. Relative image paths resolve against this file.')
    for name in ('llm', 'radio', 'flux'):
        value.add_argument('--' + name, help='Override the backbone with a local directory or model repository.')
    value.add_argument('--device', help='Defaults to cuda:LOCAL_RANK, or cuda:0 outside torchrun.')
    value.add_argument('--dtype', choices=['bfloat16', 'float32'])
    value.add_argument('--attn-implementation', choices=['sdpa', 'eager', 'flash_attention_2'])
    value.add_argument('--local-files-only', action='store_true')
    value.add_argument('--trust-checkpoint', action='store_true',
                       help='Allow pickle metadata in a trusted DeepSpeed checkpoint.')
    value.add_argument('--validate-only', action='store_true', help='Validate and preprocess inputs without loading models.')
    value.add_argument('--overwrite', action='store_true')
    value.add_argument('--quiet', action='store_true')
    return value


def _main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    from lorikeet.inputs import prepare_inputs, validate_request
    from lorikeet.loading import read_config

    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    if not 0 <= rank < world:
        arguments.error('Invalid RANK or WORLD_SIZE.')
    if args.manifest:
        if args.task or args.image or args.top or args.bottom or args.mask_top or args.mask_bottom or args.prompt or args.baseline is not None:
            arguments.error('Use per-request task, image, mask, prompt and baseline fields in the manifest.')
        requests = read_requests(args.manifest)
        defaults = {k: getattr(args, k) for k in ('seed', 'steps', 'guidance', 'depth_ensemble', 'sr_input',
                                                  'caption_views', 'max_new_tokens')}
        requests = [{**defaults, **request} for request in requests]
    else:
        if world != 1:
            arguments.error('Multi-GPU inference requires a manifest.')
        keys = ('task', 'image', 'top', 'bottom', 'mask_top', 'mask_bottom', 'prompt', 'baseline', 'seed',
                'steps', 'guidance', 'depth_ensemble', 'sr_input', 'caption_views', 'max_new_tokens')
        requests = [{k: getattr(args, k) for k in keys if getattr(args, k) is not None}]
    for request in requests:
        validate_request(request)
    config = read_config(args.config or Path(__file__).parent / 'configs/inference.json')
    for name in ('llm', 'radio', 'flux'):
        override = getattr(args, name)
        if override:
            config['backbones'][name] = {'model': str(Path(override).resolve()) if Path(override).is_dir() else override,
                                          'revision': None}
    if args.dtype:
        config['dtype'] = args.dtype
    if args.attn_implementation:
        config['attention_implementation'] = args.attn_implementation
    local = requests[rank::world]
    if args.validate_only:
        for request in local:
            inputs = prepare_inputs(request)
            shapes = {k: list(v.shape) for k, v in inputs.items() if hasattr(v, 'shape')}
            print(json.dumps({'id': request.get('id'), 'task': request['task'], 'input_shapes': shapes}))
        print(json.dumps({'status': 'inputs_valid', 'rank': rank, 'requests': len(local)}))
        return
    if not local:
        print(json.dumps({'status': 'no_assigned_requests', 'rank': rank}))
        return
    outputs = [Path(args.output) / r['id'] if args.manifest else Path(args.output) for r in local]
    for output in outputs:
        if output.exists() and (not output.is_dir() or any(output.iterdir())) and not args.overwrite:
            raise FileExistsError('Output is not an empty directory.')
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError('The checkpoint file is missing.')
    import torch
    from lorikeet.loading import build_model
    from lorikeet.pipeline import predict, save_prediction, seed_all

    torch.set_num_threads(1)
    device = args.device or f'cuda:{int(os.environ.get("LOCAL_RANK", 0))}'
    seed_all(42)
    model, report = build_model(config, args.checkpoint, device=device,
                                local_files_only=args.local_files_only, trust_checkpoint=args.trust_checkpoint)
    print(json.dumps({'status': 'model_loaded', 'rank': rank, **report}), flush=True)
    for request, output in zip(local, outputs):
        result = predict(model, request, progress_bar=not args.quiet)
        save_prediction(result, output, overwrite=args.overwrite)
        print(json.dumps({'status': 'complete', 'rank': rank, 'task': request['task'],
                          'id': request.get('id')}), flush=True)


def main(argv=None):
    return run_cli(_main, argv)


if __name__ == '__main__':
    raise SystemExit(main())
