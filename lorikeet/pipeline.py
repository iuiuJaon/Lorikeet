import json
import random
from pathlib import Path

import cv2
import numpy as np
import torch

from lorikeet.data.transforms import depth_to_norm, norm_to_depth
from lorikeet.inputs import HEIGHT, WIDTH, prepare_inputs


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def geometric_depth_ensemble(depths):
    values = np.stack(depths).astype(np.float64)
    if values.shape[0] != 3 or not np.isfinite(values).all() or not (values > 0).all():
        raise ValueError('Depth ensemble requires three finite positive depth maps.')
    return np.exp(np.mean(np.log(values), axis=0)).astype(np.float32)


def to_rgb(pixels):
    return ((np.clip(pixels, -1, 1) + 1) * 127.5).round().astype(np.uint8).transpose(1, 2, 0)


@torch.inference_mode()
def predict(model, request, progress_bar=True):
    inputs = prepare_inputs(request)
    task = request['task']
    seed = request.get('seed', 42)
    if task == 'caption_erp':
        from lorikeet.data.caption_views import VIEWS

        seed_all(seed)
        names = VIEWS if request.get('caption_views', 'single') == 'six' else ('front',)
        texts = model.caption(**inputs)
        if len(texts) != len(names) or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError('Caption inference returned empty or incomplete text.')
        return {'task': task, 'seed': seed, 'captions': dict(zip(names, texts)),
                'prompt': inputs['prompt'], 'max_new_tokens': inputs['max_new_tokens']}
    base_task = task.removesuffix('_erp')
    seeds = [seed, seed + 1000, seed + 2000] if base_task == 'depth' and request.get('depth_ensemble', True) else [seed]
    steps, guidance = request.get('steps', 50), request.get('guidance', 4.5)
    depths, arrays = [], {}
    for current_seed in seeds:
        seed_all(current_seed)
        pixels = model.generate_erp(
            **inputs, cfg_scale=guidance, num_steps=steps,
            generator=torch.Generator(device=model.device).manual_seed(current_seed),
            progress_bar=progress_bar)
        if pixels.shape != (1, 3, HEIGHT, WIDTH) or not torch.isfinite(pixels).all().item():
            raise ValueError('The model returned an invalid panorama.')
        pixels = pixels[0].float().cpu().numpy()
        if base_task == 'depth':
            depth = norm_to_depth((pixels.mean(0) + 1) / 2).astype(np.float32)
            depths.append(depth)
            arrays[f'depth_seed_{current_seed}.npy'] = depth
        elif base_task == 'normal':
            arrays['normals.npy'] = pixels.transpose(1, 2, 0)
        else:
            rgb = to_rgb(pixels)
    if depths:
        arrays['depth_single.npy'] = depths[0]
        if len(depths) == 3:
            arrays['depth_ensemble.npy'] = geometric_depth_ensemble(depths)
        depth = arrays.get('depth_ensemble.npy', depths[0])
        rgb = np.repeat((depth_to_norm(depth) * 255).round().astype(np.uint8)[..., None], 3, axis=2)
    elif base_task == 'normal':
        rgb = to_rgb(arrays['normals.npy'].transpose(2, 0, 1))
    elif base_task == 'instance':
        from lorikeet.instance import decode_v32

        arrays['instances.npy'] = decode_v32(rgb)
    result = {'task': task, 'seeds': seeds, 'steps': steps, 'guidance': guidance,
              'rgb': rgb, 'arrays': arrays}
    if task in ('addition', 'erasure', 'inpainting', 'outpainting'):
        result['instruction'] = request['prompt']
    if base_task == 'sr':
        result['sr_input'] = request.get('sr_input', 'sharp')
    return result


def save_prediction(result, output, overwrite=False):
    output = Path(output)
    if output.exists() and any(output.iterdir()) and not overwrite:
        raise FileExistsError('Output directory is not empty.')
    output.mkdir(parents=True, exist_ok=True)
    metadata = {k: v for k, v in result.items() if k not in ('rgb', 'arrays')}
    files = []
    if 'rgb' in result:
        if not cv2.imwrite(str(output / 'prediction.png'), cv2.cvtColor(result['rgb'], cv2.COLOR_RGB2BGR)):
            raise OSError('Failed to save prediction.png.')
        files.append('prediction.png')
        for name, value in result['arrays'].items():
            np.save(output / name, value, allow_pickle=False)
            files.append(name)
        if 'instances.npy' in result['arrays']:
            labels = result['arrays']['instances.npy'].astype(np.uint16)
            if not cv2.imwrite(str(output / 'instances.png'), labels):
                raise OSError('Failed to save instances.png.')
            files.append('instances.png')
    else:
        (output / 'captions.json').write_text(json.dumps(result['captions'], indent=2) + '\n', encoding='utf-8')
        files.append('captions.json')
    metadata['files'] = files
    temporary = output / 'metadata.json.tmp'
    temporary.write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(output / 'metadata.json')
    return metadata
