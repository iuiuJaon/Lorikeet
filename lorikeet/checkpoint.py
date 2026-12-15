from collections.abc import Mapping
from pathlib import Path

import torch


def read_checkpoint(path, trust_checkpoint=False):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError('The checkpoint file is missing.')
    if path.suffix == '.safetensors':
        from safetensors.torch import load_file

        weights = load_file(str(path), device='cpu')
    else:
        weights = torch.load(path, map_location='cpu', mmap=True,
                             weights_only=not trust_checkpoint)
        if isinstance(weights, Mapping):
            if 'module' in weights:
                weights = weights['module']
            elif 'state_dict' in weights:
                weights = weights['state_dict']
    if not isinstance(weights, Mapping) or not weights:
        raise ValueError('The checkpoint must contain a nonempty tensor state dictionary.')
    if any(not isinstance(k, str) or not isinstance(v, torch.Tensor)
           for k, v in weights.items()):
        raise ValueError('Every checkpoint entry must have a string key and a tensor value.')
    return weights


def load_checkpoint(model, weights):
    expected = model.state_dict()
    frozen = {
        name for name, _ in model.named_parameters(remove_duplicate=False)
        if name.startswith(('vae.', 'visual_encoder.'))
    }
    missing = set(expected) - set(weights)
    unexpected = set(weights) - set(expected)
    required_missing = missing - frozen
    mismatched = [name for name in set(weights) & set(expected)
                  if weights[name].shape != expected[name].shape]
    if required_missing or unexpected or mismatched:
        raise ValueError(
            f'Checkpoint does not match LorikeetV1: missing={sorted(required_missing)[:16]}, '
            f'unexpected={sorted(unexpected)[:16]}, shape_mismatch={sorted(mismatched)[:16]}')
    model.load_state_dict(weights, strict=False)
    return {'loaded_tensors': len(weights), 'omitted_backbone_parameters': len(missing)}
