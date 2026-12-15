import math

import torch
import torch.nn as nn
from einops import rearrange
from torch.nn.utils.rnn import pad_sequence

from lorikeet.models.connector import ConnectorConfig, ConnectorEncoder
from lorikeet.models.flux2_vae_utils import latents_to_pixels, pixels_to_latents

INPUT_IMAGE_TOKEN_INDEX = -200
QUERY_TOKEN_INDEX = -400
DEFAULT_IMAGE_TOKEN = '<image>'


class LorikeetBase(nn.Module):
    def __init__(self, llm, tokenizer, visual_encoder, vae, transformer, test_scheduler, connector_config):
        super().__init__()
        self.llm, self.tokenizer, self.visual_encoder = llm, tokenizer, visual_encoder
        self.vae, self.transformer = vae, transformer
        self.test_scheduler = test_scheduler
        self.max_length, self.fold_size, self.num_queries = 256, 2, 64
        self.use_baseline, self.two_end_rotate, self.padding_n = True, False, 1
        self.connector_2 = ConnectorEncoder(ConnectorConfig(**connector_config))
        self.llm2connector_2 = nn.Linear(llm.config.hidden_size, self.connector_2.config.hidden_size)
        self.projector_2 = nn.Linear(self.connector_2.config.hidden_size, transformer.config.joint_attention_dim)
        nn.init.zeros_(self.projector_2.weight)
        nn.init.zeros_(self.projector_2.bias)
        self.meta_queries = nn.Parameter(torch.empty(self.num_queries, llm.config.hidden_size))
        nn.init.normal_(self.meta_queries, std=1 / math.sqrt(llm.config.hidden_size))
        self.mask_embed = nn.Conv2d(1, transformer.config.in_channels, 3, padding=1, padding_mode='circular')
        nn.init.zeros_(self.mask_embed.weight)
        nn.init.zeros_(self.mask_embed.bias)
        radio_dim = visual_encoder.model.embed_dim * self.fold_size ** 2
        self.und_projector = nn.Sequential(nn.Linear(radio_dim, llm.config.hidden_size), nn.GELU(),
                                           nn.Linear(llm.config.hidden_size, llm.config.hidden_size))
        self.vae.requires_grad_(False)
        self.visual_encoder.requires_grad_(False)
        self.llm.requires_grad_(False)
        self.transformer.requires_grad_(False)
        self.llm.config.use_cache = False

    @property
    def device(self):
        return self.meta_queries.device

    @property
    def dtype(self):
        return self.meta_queries.dtype

    def train(self, mode=True):
        super().train(mode)
        self.vae.eval()
        self.visual_encoder.eval()
        return self

    def extract_visual_features(self, pixel_values):
        height, width = pixel_values.shape[-2:]
        with torch.no_grad():
            _, features = self.visual_encoder((pixel_values + 1.) / 2.)
        patch_size = int((height * width // features.shape[1]) ** .5)
        height, width = height // (patch_size * self.fold_size), width // (patch_size * self.fold_size)
        return rearrange(features, 'b (h p w q) d -> b (h w) (p q d)', h=height, w=width, p=self.fold_size, q=self.fold_size)

    def prepare_gen_prompts(self, texts):
        prompts = [f'<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n' for text in texts]
        inputs = self.tokenizer(prompts, add_special_tokens=True, return_tensors='pt', padding=True, padding_side='left')
        for text, mask in zip(texts, inputs['attention_mask']):
            if ('Task: ERP object addition.' in text or 'Task: ERP object removal.' in text) and int(mask.sum()) > self.max_length:
                raise ValueError('Approved editing instruction exceeds 256-token prompt budget')
        return {key: value.to(self.device) for key, value in inputs.items() if key in ('input_ids', 'attention_mask')}

    def prepare_forward_input(self, query_embeds, input_ids, attention_mask):
        batch, count, _ = query_embeds.shape
        input_ids = torch.cat([input_ids, input_ids.new_full((batch, count), QUERY_TOKEN_INDEX)], dim=1)
        attention_mask = torch.cat([attention_mask.bool(), attention_mask.new_ones((batch, count)).bool()], dim=1)
        position_ids = torch.cumsum(attention_mask, dim=1) - 1
        position_ids.clamp_min_(0)
        embeds = query_embeds.new_zeros((*input_ids.shape, self.llm.config.hidden_size))
        query_mask = input_ids == QUERY_TOKEN_INDEX
        embeds[query_mask] = query_embeds.flatten(0, 1)
        embeds[~query_mask] = self.llm.get_input_embeddings()(input_ids[~query_mask])
        return {'inputs_embeds': embeds, 'attention_mask': attention_mask, 'position_ids': position_ids}

    def prepare_und_prompts(self, conversations, data_type='image2text', image_lengths=None):
        ids, labels = [], []
        if data_type != 'image2text' or not isinstance(image_lengths, int):
            raise ValueError('Caption inputs require a fixed image token count')
        for conv in conversations:
            item = conv[0]
            text = f'<|im_start|>user\n{item["input"]}<|im_end|>\n<|im_start|>assistant\n'
            before, after = text.split(DEFAULT_IMAGE_TOKEN)
            prefix = self.tokenizer.encode(before, add_special_tokens=False) + [INPUT_IMAGE_TOKEN_INDEX] * image_lengths
            prefix += self.tokenizer.encode(after, add_special_tokens=False)
            output = self.tokenizer.encode(item['output'] + '<|im_end|>', add_special_tokens=False)
            suffix = self.tokenizer.encode('\n', add_special_tokens=False)
            ids.append(torch.tensor(prefix + output + suffix, device=self.device))
            labels.append(torch.tensor([-100] * len(prefix) + output + [-100] * len(suffix), device=self.device))
        lengths = [len(value) for value in ids]
        input_ids = pad_sequence(ids, batch_first=True, padding_value=0, padding_side='left')
        labels = pad_sequence(labels, batch_first=True, padding_value=-100, padding_side='left')
        attention = torch.zeros_like(input_ids, dtype=torch.bool)
        for i, length in enumerate(lengths):
            attention[i, -length:] = True
        positions = (attention.cumsum(dim=1) - 1).clamp_min(0)
        return {'input_ids': input_ids, 'labels': labels, 'attention_mask': attention, 'position_ids': positions}

    @torch.no_grad()
    def pixels_to_latents(self, value, sample_mode='sample'):
        return pixels_to_latents(self.vae, value, sample_mode)

    @torch.no_grad()
    def latents_to_pixels(self, value):
        return latents_to_pixels(self.vae, value)

    @torch.no_grad()
    def caption(self, views, prompt='Describe this panoramic view.', max_new_tokens=256):
        import torch.nn.functional as F
        views = F.interpolate(views.to(self.device, self.dtype), (448, 896), mode='bilinear', align_corners=False)
        image_embeds = self.und_projector(self.extract_visual_features(views))
        ids = self.prepare_und_prompts([[{'input': f'{DEFAULT_IMAGE_TOKEN}\n{prompt}', 'output': ''}]
                                       for _ in views], image_lengths=image_embeds.shape[1])
        end_count = len(self.tokenizer.encode('<|im_end|>\n', add_special_tokens=False))
        input_ids = ids['input_ids'][:, :-end_count]
        embeds = image_embeds.new_zeros((*input_ids.shape, self.llm.config.hidden_size))
        mask = input_ids == INPUT_IMAGE_TOKEN_INDEX
        embeds[mask] = image_embeds.flatten(0, 1)
        embeds[~mask] = self.llm.get_input_embeddings()(input_ids[~mask])
        generated = self.llm.generate(inputs_embeds=embeds, attention_mask=ids['attention_mask'][:, :-end_count],
                                      use_cache=True, do_sample=False, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tokenizer.eos_token_id, eos_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)
