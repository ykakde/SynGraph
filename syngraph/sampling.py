"""Deterministic few-step sampling shared by all compared models.
Same initial noise per prompt for every model -> paired comparisons."""
import torch
from .encoder import collate_graphs


@torch.no_grad()
def generate(unet, vae, scheduler, clip_states, graphs, adapter=None, vocab=None, seeds=None,
             steps=4, guidance=1.5, uncond_state=None, latent_hw=64, dtype=torch.float16, no_edges=False):
    """clip_states [B,77,768]; graphs list (used only if an adapter is given).
    Returns images as uint8 [B,H,W,3] (or latents if vae is None)."""
    dev = clip_states.device
    B = clip_states.shape[0]
    lat = torch.stack([torch.randn(4, latent_hw, latent_hw, generator=torch.Generator().manual_seed(int(s)))
                       for s in seeds]).to(dev, dtype) * scheduler.init_noise_sigma
    kw = {}
    if adapter is not None:
        g = collate_graphs(graphs, vocab, no_edges=no_edges)
        g = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in g.items()}
        tok, mask = adapter(g)
        kw = dict(syntax_tokens=tok.to(dtype), syntax_mask=mask)
    cfg = guidance > 1.0 and uncond_state is not None
    if cfg:
        cond = torch.cat([uncond_state.expand(B, -1, -1), clip_states])
        if kw:
            kw = dict(syntax_tokens=torch.cat([kw["syntax_tokens"]] * 2),
                      syntax_mask=torch.cat([torch.zeros_like(kw["syntax_mask"]), kw["syntax_mask"]]))
    gens = [torch.Generator().manual_seed(int(s) + 10**6) for s in seeds]  # step-noise generators
    scheduler.set_timesteps(steps, device=dev)
    for t in scheduler.timesteps:
        x = torch.cat([lat] * 2) if cfg else lat
        x = scheduler.scale_model_input(x, t)
        eps = unet(x, t, encoder_hidden_states=cond if cfg else clip_states,
                   cross_attention_kwargs=kw or None).sample
        if cfg:
            eu, ec = eps.chunk(2)
            eps = eu + guidance * (ec - eu)
        lat = scheduler.step(eps, t, lat, generator=gens).prev_sample
    if vae is None:
        return lat
    img = vae.decode(lat / vae.config.scaling_factor).sample
    return ((img.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu()
