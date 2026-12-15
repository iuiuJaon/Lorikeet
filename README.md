# LorikeetV1 Inference

Inference code for LorikeetV1, covering all 14 panoramic task branches.
The source preserves the Stage II model architecture, task prompts, input
preprocessing, and output decoding used by the final inference pipeline.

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

Obtain these external backbones and a trained LorikeetV1 Stage II checkpoint:

| Component | Model |
| --- | --- |
| Language model | `Qwen/Qwen2.5-1.5B-Instruct` |
| Visual encoder | `nvidia/C-RADIOv3-H` |
| Transformer and VAE | `black-forest-labs/FLUX.2-klein-base-9B` |
| Task model | Your trained LorikeetV1 Stage II checkpoint |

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

Checkpoints may be a tensor state dictionary, a `.safetensors` file, or a `.pt`
dictionary containing `module` or `state_dict`. Trainable LorikeetV1 tensors
must all be present. Frozen VAE and RADIO parameters may be omitted when the
original official backbones are supplied. Missing buffers, incorrect shapes,
and unexpected tensors are rejected. A backbone alone is not a trained
LorikeetV1 checkpoint.

A trusted DeepSpeed ZeRO-2 `mp_rank_00_model_states.pt` can be loaded directly
with `--trust-checkpoint`; that option permits pickle metadata. To extract a
portable tensor-only checkpoint, write it outside this repository:

```bash
python tools/export_inference_checkpoint.py \
  --input ../checkpoints/model_states.pt \
  --output ../exported/lorikeet_stage2.pt \
  --trust-checkpoint
```

This extracts the saved model tensors, preserving their precision. It does
not reconstruct FP32 tensors from optimizer shards and does not support
partitioned ZeRO-3 model states.

## Batch and multi-GPU inference

[examples/requests.jsonl](examples/requests.jsonl) illustrates the request
format. Supply your own images; example images are not bundled. Each nonempty
line is a JSON object with a unique `id` and `task`. Relative input paths resolve
against the manifest directory. Per-request settings override CLI defaults.

```bash
python infer.py --checkpoint weights/lorikeet_stage2.pt \
  --manifest examples/requests.jsonl --output outputs/batch
```

Four independent GPU processes:

```bash
torchrun --standalone --nproc_per_node=4 infer.py \
  --checkpoint weights/lorikeet_stage2.pt \
  --manifest examples/requests.jsonl --output outputs/batch4 --quiet
```

For multiple nodes, use standard `torchrun` rendezvous arguments on every node.
Requests are assigned by global rank without DDP or gradient synchronization.
Each process uses `cuda:LOCAL_RANK`. All nodes must see the same manifest,
model directories, and output filesystem. Any process failure means the batch
is incomplete; there is no automatic metric aggregation.

The output directory for each sample is `output/id`. Existing nonempty output
directories are rejected unless `--overwrite` is given.

## Input validation and CPU tests

Validate images and request formatting without downloading or loading models:

```bash
python infer.py --checkpoint weights/lorikeet_stage2.pt \
  --task erasure --image inputs/panorama.png \
  --prompt "Remove the red chair beside the table." \
  --output outputs/check --validate-only
python -B -m unittest discover -s tests -v
```

`--validate-only` validates inputs, not checkpoint contents or GPU compatibility.
