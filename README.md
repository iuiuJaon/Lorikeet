# Lorikeet: A Unified Multimodal Model for Panoramic Photography, Perception, and Editing

Junsong Zhang<sup>1</sup>, Ziyang Wang<sup>1</sup>, Zhijie Shen<sup>1</sup>, Yinxi He<sup>1</sup>, Chunyu Lin<sup>1</sup>,<br>
Lang Nie<sup>2</sup>, Rongxin Xu<sup>3</sup>, Tao Hu<sup>3</sup>, Huaida Liu<sup>3</sup>, Kang Liao<sup>4</sup>

<sup>1</sup> Beijing Jiaotong University &nbsp; · &nbsp; <sup>2</sup> Chongqing University of Posts and Telecommunications<br>
<sup>3</sup> DJI &nbsp; · &nbsp; <sup>4</sup> Nanyang Technological University

[![arXiv](https://img.shields.io/badge/arXiv-Paper-b31b1b?style=plastic)](https://arxiv.org/abs/2612.26249)
[![Project Page](https://img.shields.io/badge/Project-Page-brightgreen?style=plastic)](https://oceanwzy.github.io/Lorikeet/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-FFD21E?style=plastic)](https://huggingface.co/papers/2612.26249)

![](intro.png)

Inference code for Lorikeet, covering all 14 panoramic task branches.
The source preserves the Stage II model architecture, task prompts, input
preprocessing, and output decoding used by the final inference pipeline.

## Overview Video

https://github.com/user-attachments/assets/cfebc30d-178a-48c5-88af-440ed7e63039

[Watch in 1080p](https://oceanwzy.github.io/Lorikeet/assets/lorikeet-film.mp4) · [Browse video chapters](https://oceanwzy.github.io/Lorikeet/#film)

## Installation

Use Python 3.10 or 3.11 and a CUDA GPU with enough memory for the complete model.
One process loads the full model on one GPU; multiple GPUs process independent
samples. Multi-GPU inference does not split a model across devices.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python infer.py --help
```

The dependency file targets PyTorch 2.6, Transformers 4.49, and Diffusers 0.38.
Choose a PyTorch CUDA build appropriate for your machine. SDPA is the default
attention backend and requires no FlashAttention installation. The original
training and evaluation used FlashAttention 2; select it to reproduce that
backend:

```bash
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

CPU tests exercise input handling, checkpoint validation, and output decoding.
Actual model inference requires a separate CUDA validation run. A full model
also needs substantial host RAM during loading.

## Model files

Obtain these external backbones and a trained Lorikeet Stage II checkpoint:

| Component | Model |
| --- | --- |
| Language model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Visual encoder | `nvidia/C-RADIOv3-H` |
| Transformer and VAE | `black-forest-labs/FLUX.2-klein-base-9B` |
| Task model | Your trained Lorikeet Stage II checkpoint |

The default configuration is [lorikeet/configs/inference.json](lorikeet/configs/inference.json).
Qwen and RADIO revisions match the original backbone snapshots. The FLUX entry
uses the provider's default revision; set `revision` to the version used for
your checkpoint, or use the original local backbone directory.

The loader uses the official Hugging Face `AutoModel` implementation of RADIO
with `trust_remote_code=True`. Download the **complete** RADIO snapshot,
including its Python implementation. A directory containing only `config.json`
and `model.safetensors` is insufficient for offline loading. The official
model implementation is external to this repository.

By default, backbone files are resolved or downloaded through Hugging Face.
For offline use, provide complete local directories:

```bash
python infer.py \
  --checkpoint weights/lorikeet_stage2.pt \
  --llm weights/Qwen2.5-1.5B-Instruct \
  --radio weights/C-RADIOv3-H \
  --flux weights/FLUX.2-klein-base-9B \
  --local-files-only \
  --task erasure --image inputs/panorama.png \
  --prompt "Remove the red chair beside the table." \
  --output outputs/erasure
```

## BibTeX

```bibtex
@misc{zhang2026lorikeetunifiedmultimodalmodel,
  title = {Lorikeet: A Unified Multimodal Model for Panoramic Photography, Perception, and Editing},
  author = {Junsong Zhang and Ziyang Wang and Zhijie Shen and Yinxi He and Chunyu Lin and Lang Nie and Rongxin Xu and Tao Hu and Huaida Liu and Kang Liao},
  year = {2026},
  eprint = {2612.26249},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.26249}
}
```
