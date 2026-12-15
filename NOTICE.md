# Attribution and third-party dependencies

The LorikeetV1 source retains the existing S-Lab License 1.0 in `LICENSE`.
That license permits redistribution and use for non-commercial purposes.

`lorikeet/models/connector/modeling_connector.py` contains code adapted from
Google AI and Hugging Face Transformers. Its original copyright and Apache
License 2.0 header are retained. The full Apache license is provided in
`licenses/Apache-2.0.txt`. The connector is used here for inference only.

Qwen, NVIDIA C-RADIOv3-H, and FLUX.2-klein-base-9B are external dependencies.
Their model files and RADIO implementation are obtained separately from
their respective providers and remain subject to their own license terms.
No NVIDIA RADIO source is redistributed in this repository.

External model sources:

- https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct
- https://huggingface.co/nvidia/C-RADIOv3-H
- https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B
