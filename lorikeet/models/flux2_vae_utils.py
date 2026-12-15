import torch

def patchify_latents(latents):
    (b, c, h, w) = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2)
    latents = latents.permute(0, 1, 3, 5, 2, 4)
    latents = latents.reshape(b, c * 4, h // 2, w // 2)
    return latents

def unpatchify_latents(latents):
    (b, c4, h, w) = latents.shape
    c = c4 // 4
    latents = latents.reshape(b, c, 2, 2, h, w)
    latents = latents.permute(0, 1, 4, 2, 5, 3)
    latents = latents.reshape(b, c, h * 2, w * 2)
    return latents

def pack_latents(latents):
    (b, c, h, w) = latents.shape
    tokens = latents.view(b, c, h * w).permute(0, 2, 1).contiguous()
    return (tokens, (h, w))

def unpack_latents(tokens, hw):
    (h, w) = hw
    (b, n, c) = tokens.shape
    assert n == h * w, f'Token count {n} != H*W {h * w}'
    latents = tokens.permute(0, 2, 1).reshape(b, c, h, w).contiguous()
    return latents

def _bn_stats(vae, device, dtype):
    mean = vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
    std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(device, dtype)
    return (mean, std)

@torch.no_grad()
def pixels_to_latents(vae, x, sample_mode='sample'):
    posterior = vae.encode(x).latent_dist
    z = posterior.mode() if sample_mode == 'argmax' else posterior.sample()
    z = patchify_latents(z)
    (mean, std) = _bn_stats(vae, z.device, z.dtype)
    z = (z - mean) / std
    return z

@torch.no_grad()
def latents_to_pixels(vae, z):
    (mean, std) = _bn_stats(vae, z.device, z.dtype)
    z = z * std + mean
    z = unpatchify_latents(z)
    x = vae.decode(z, return_dict=False)[0]
    return x
