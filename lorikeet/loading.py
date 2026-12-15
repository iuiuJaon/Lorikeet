import json
from pathlib import Path

import torch

from lorikeet.checkpoint import load_checkpoint, read_checkpoint


def read_config(path):
    path = Path(path).resolve()
    config = json.loads(path.read_text(encoding='utf-8'))
    for name in ('llm', 'radio', 'flux'):
        entry = config['backbones'][name]
        value = entry['model']
        if value.startswith(('.', '/')):
            local_path = Path(value).expanduser()
            if not local_path.is_absolute():
                local_path = path.parent / local_path
            entry['model'] = str(local_path.resolve())
    if config['dtype'] not in ('bfloat16', 'float32'):
        raise ValueError('Supported dtypes are bfloat16 and float32.')
    if config['attention_implementation'] not in ('sdpa', 'eager', 'flash_attention_2'):
        raise ValueError('Unsupported attention implementation.')
    return config


def build_model(config, checkpoint, device='cuda:0', local_files_only=False,
                trust_checkpoint=False):
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
    from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModel
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    from lorikeet.models.erp import LorikeetERP

    device = torch.device(device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Run inference on a CUDA machine.')
    dtype = getattr(torch, config['dtype'])
    common = {'local_files_only': local_files_only, 'torch_dtype': dtype}
    attention = config['attention_implementation']

    def kwargs(name):
        return {'revision': config['backbones'][name].get('revision'), **common}

    def strict_load(loader, model_id, **options):
        value, info = loader(model_id, output_loading_info=True, **options)
        if any(info.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')):
            raise ValueError('Backbone loading failed. Check the model files and revisions.')
        return value

    paths = {name: entry['model'] for name, entry in config['backbones'].items()}
    llm = strict_load(AutoModelForCausalLM.from_pretrained, paths['llm'],
                      attn_implementation=attention, **kwargs('llm'))
    tokenizer = AutoTokenizer.from_pretrained(
        paths['llm'], revision=config['backbones']['llm'].get('revision'),
        local_files_only=local_files_only)
    radio = strict_load(AutoModel.from_pretrained, paths['radio'],
                        trust_remote_code=True, **kwargs('radio'))
    transformer = strict_load(Flux2Transformer2DModel.from_pretrained, paths['flux'],
                              subfolder='transformer', low_cpu_mem_usage=False, **kwargs('flux'))
    vae = strict_load(AutoencoderKLFlux2.from_pretrained, paths['flux'],
                      subfolder='vae', **kwargs('flux'))
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        paths['flux'], subfolder='scheduler',
        revision=config['backbones']['flux'].get('revision'), local_files_only=local_files_only)
    connector = {**config['connector'], '_attn_implementation': attention}
    model = LorikeetERP(llm, tokenizer, radio, vae, transformer, scheduler, connector).to(dtype=dtype)
    weights = read_checkpoint(checkpoint, trust_checkpoint)
    report = load_checkpoint(model, weights)
    del weights
    model.requires_grad_(False).eval().to(device)
    return model, report
