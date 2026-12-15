import math
import torch
import torch.nn.functional as F
from lorikeet.models.base import LorikeetBase
from lorikeet.models.flux2_vae_utils import pack_latents, unpack_latents

REF_T_SCALE = 10

def _compute_empirical_mu(image_seq_len, num_steps):
    (a1, b1) = (8.73809524e-05, 1.89833333)
    (a2, b2) = (0.00016927, 0.45666666)
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)

def _time_shift_exponential(mu, sigma):
    e = math.exp(mu)
    return e / (e + (1.0 / sigma - 1.0))

def _make_img_ids(h, w, t_coord, device, dtype):
    t = torch.tensor([t_coord], dtype=torch.float32)
    hh = torch.arange(h, dtype=torch.float32)
    ww = torch.arange(w, dtype=torch.float32)
    l = torch.arange(1, dtype=torch.float32)
    ids = torch.cartesian_prod(t, hh, ww, l)
    return ids.unsqueeze(0).to(device=device, dtype=dtype)

def _make_txt_ids(seq_len, device, dtype):
    t = torch.arange(1, dtype=torch.float32)
    h = torch.arange(1, dtype=torch.float32)
    w = torch.arange(1, dtype=torch.float32)
    l = torch.arange(seq_len, dtype=torch.float32)
    ids = torch.cartesian_prod(t, h, w, l)
    return ids.unsqueeze(0).to(device=device, dtype=dtype)

class LorikeetERP(LorikeetBase):

    TASKS = ('stitch', 'depth', 'depth_erp', 'normal', 'normal_erp', 'instance', 'instance_erp', 'sr', 'sr_erp', 'inpainting', 'outpainting', 'addition', 'erasure')
    EDITING_TASKS = frozenset(('addition', 'erasure', 'inpainting', 'outpainting'))
    DEFAULT_CFG = {task: 4.5 for task in TASKS}

    def _encode_view(self, pixel_values, mask_1hw):
        lat = self.pixels_to_latents(pixel_values, sample_mode='argmax')
        (b, c, h, w) = lat.shape
        mask = mask_1hw[:, None].to(dtype=lat.dtype)
        mask = F.interpolate(mask, size=(h, w), mode='bilinear', align_corners=False)
        mask = mask.to(dtype=self.mask_embed.weight.dtype)
        mask_emb = self.mask_embed(mask).to(dtype=lat.dtype)
        return lat + mask_emb

    def _seq_cond(self, q_hidden):
        x_2 = self.connector_2(self.llm2connector_2(q_hidden))
        x_2 = self.projector_2(x_2)
        return x_2

    def _flux2_forward(self, noisy, cond_views, prompt_emb):
        (device, dtype) = (noisy.device, noisy.dtype)
        (b, c, h, w) = noisy.shape
        p = self.padding_n
        if p > 0:
            noisy_pad = torch.cat([noisy[..., -p:], noisy, noisy[..., :p]], dim=-1)
            wp = w + 2 * p
        else:
            noisy_pad = noisy
            wp = w
        (tok_noisy, hw) = pack_latents(noisy_pad)
        seq = [tok_noisy]
        ids = [_make_img_ids(h, wp, 0, device, dtype).expand(b, -1, -1)]
        for (i, cv) in enumerate(cond_views):
            (tok_c, _) = pack_latents(cv)
            seq.append(tok_c)
            ids.append(_make_img_ids(h, w, REF_T_SCALE * (i + 1), device, dtype).expand(b, -1, -1))
        hidden = torch.cat(seq, dim=1)
        img_ids = torch.cat(ids, dim=1)
        txt_ids = _make_txt_ids(prompt_emb.shape[1], device, dtype).expand(b, -1, -1)
        guidance = torch.zeros(b, device=device, dtype=dtype)
        out = self.transformer(hidden_states=hidden, encoder_hidden_states=prompt_emb, timestep=self._cur_timestep, img_ids=img_ids, txt_ids=txt_ids, guidance=guidance, return_dict=False)[0]
        pred_noisy = out[:, :h * wp]
        pred = unpack_latents(pred_noisy, hw)
        if p > 0:
            pred = pred[..., p:-p]
        return pred

    @torch.no_grad()
    def generate_erp(self, pixel_values_top, pixel_values_bottom, mask_top, mask_bottom, task='stitch', cfg_scale=None, num_steps=50, generator=None, height=512, width=1024, baseline_text=None, task_text=None, detail_text=None, progress_bar=True):
        from lorikeet.data.transforms import TASK_PROMPTS
        if task_text is None or detail_text is None:
            if task not in TASK_PROMPTS:
                raise ValueError(f'Unknown task {task}. Editing tasks require task_text and detail_text.')
            if task_text is None:
                task_text = TASK_PROMPTS[task]['task']
            if detail_text is None:
                detail_text = TASK_PROMPTS[task]['detail']
        if cfg_scale is None:
            cfg_scale = self.DEFAULT_CFG.get(task, 4.5)
        (device, dtype) = (self.device, self.dtype)
        top = pixel_values_top.to(device=device, dtype=dtype)
        bot = pixel_values_bottom.to(device=device, dtype=dtype)
        m_top = mask_top.to(device=device, dtype=dtype)
        m_bot = mask_bottom.to(device=device, dtype=dtype)
        if top.ndim == 3:
            top = top.unsqueeze(0)
        if bot.ndim == 3:
            bot = bot.unsqueeze(0)
        if m_top.ndim == 2:
            m_top = m_top.unsqueeze(0)
        if m_bot.ndim == 2:
            m_bot = m_bot.unsqueeze(0)
        b = top.shape[0]
        top_cond = self._encode_view(top, m_top)
        bot_cond = self._encode_view(bot, m_bot)
        base_seg = ' ' + baseline_text if self.use_baseline and baseline_text else ''
        prompt = [task_text + ' ' + detail_text + base_seg] * b
        cfg_prompt = [task_text + base_seg] * b
        text_inputs = self.prepare_gen_prompts(prompt + cfg_prompt)
        hidden_states = self.meta_queries[None].expand(2 * b, self.num_queries, -1).to(dtype=self.dtype)
        inputs = self.prepare_forward_input(query_embeds=hidden_states, **text_inputs)
        output = self.llm.model(**inputs, return_dict=True)
        q_hidden = output.last_hidden_state[:, -self.num_queries:]
        prompt_emb = self._seq_cond(q_hidden)
        (prompt_pos, prompt_neg) = (prompt_emb[:b], prompt_emb[b:])
        (lh, lw) = (height // 16, width // 16)
        latent_ch = self.transformer.config.in_channels
        latents = torch.randn(b, latent_ch, lh, lw, device=device, dtype=dtype, generator=generator)
        image_seq_len = lh * lw
        mu = _compute_empirical_mu(image_seq_len, num_steps)
        self.test_scheduler.set_timesteps(num_steps, device=device, mu=mu)
        timesteps = self.test_scheduler.timesteps
        iterator = timesteps
        if progress_bar:
            from tqdm import tqdm
            iterator = tqdm(timesteps)
        roll_step = lw // 4 if self.two_end_rotate else 0
        total_shift = 0
        for (step_i, t) in enumerate(iterator):
            if roll_step and step_i > 0:
                latents = torch.roll(latents, shifts=roll_step, dims=-1)
                top_cond = torch.roll(top_cond, shifts=roll_step, dims=-1)
                bot_cond = torch.roll(bot_cond, shifts=roll_step, dims=-1)
                total_shift = (total_shift + roll_step) % lw
            self._cur_timestep = t.expand(b).to(dtype) / 1000.0
            v_pos = self._flux2_forward(latents, [top_cond, bot_cond], prompt_pos)
            v_neg = self._flux2_forward(latents, [top_cond, bot_cond], prompt_neg)
            v = v_neg + cfg_scale * (v_pos - v_neg)
            latents = self.test_scheduler.step(v, t, latents, return_dict=False)[0]
        if total_shift:
            latents = torch.roll(latents, shifts=-total_shift, dims=-1)
        return self.latents_to_pixels(latents)
