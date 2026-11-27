"""Shared training step for SynGraph, the LoRA baseline and the ablation.
Used unchanged by the CPU dry run and the Colab pipeline."""
import torch
import torch.nn.functional as F
from .encoder import collate_graphs
from .diffusion import binding_loss, WHOLE_OBJECT

VARIANTS = {
    # name:            syntax tokens, binding loss, graph mode
    # paper name: LoRA baseline
    "lora":            dict(syntax=False, bind=False, graph="dep"),
    # paper name: SynGraph-I (binding loss on all trainable weights, every timestep)
    "syngraph":        dict(syntax=True,  bind=True,  graph="dep"),
    # paper name: SynGraph-II w/o L_bind (ablation)
    "abl_no_bind":     dict(syntax=True,  bind=False, graph="dep"),
    # paper name: SynGraph-II: whole-object nouns excluded from negatives, loss only
    #     for t < 600, weight 0.05, binding gradient routed only into the syntax
    #     branch (see colab_run.stage_train)
    "syngraph_v2":     dict(syntax=True,  bind=True,  graph="dep", v2=True),
}
V2_T_MAX, V2_W_BIND = 600, 0.05


def train_step(unet, adapter, scheduler, latents, clip_states, graphs, vocab, variant,
               w_bind=0.05, cond_drop=0.1, uncond_state=None, generator=None, parts=False):
    """latents: [B,4,h,w] (already scaled); clip_states: [B,77,768];
    graphs: list of parsed caption graphs. Returns (total, mse, bind) losses."""
    cfg = VARIANTS[variant]
    B = latents.shape[0]
    dev = latents.device
    noise = torch.randn(latents.shape, generator=generator, device=dev, dtype=latents.dtype)
    t = torch.randint(0, scheduler.config.num_train_timesteps, (B,), device=dev, generator=generator)
    noisy = scheduler.add_noise(latents, noise, t)

    # classifier-free-guidance dropout: empty prompt, no syntax, no binding
    drop = torch.rand(B, device=dev, generator=generator) < cond_drop
    if uncond_state is not None and drop.any():
        clip_states = torch.where(drop[:, None, None], uncond_state.expand_as(clip_states), clip_states)

    kwargs, store = {}, None
    if cfg["syntax"]:
        g = collate_graphs(graphs, vocab, no_edges=cfg["graph"] == "none")
        g = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in g.items()}
        tok, mask = adapter(g)
        mask = mask & ~drop[:, None]
        kwargs.update(syntax_tokens=tok, syntax_mask=mask)
    if cfg["bind"]:
        store = []
        kwargs["attn_store"] = store
    pred = unet(noisy, t, encoder_hidden_states=clip_states,
                cross_attention_kwargs=kwargs or None).sample
    target = noise if scheduler.config.prediction_type == "epsilon" else scheduler.get_velocity(latents, noise, t)
    mse = F.mse_loss(pred.float(), target.float())
    bind = None
    if cfg["bind"]:
        kept = [gr if not d else {**gr, "pairs": []} for gr, d in zip(graphs, drop.tolist())]
        if cfg.get("v2"):
            bind = binding_loss(store, kept, valid=(t < V2_T_MAX).tolist(), exclude_neg=WHOLE_OBJECT)
            w_bind = V2_W_BIND
        else:
            bind = binding_loss(store, kept)
    total = mse + (w_bind * bind if bind is not None else 0.0)
    if parts:   # v2: caller routes the two losses to different parameter sets
        return mse, (w_bind * bind if bind is not None else None), (bind.detach() if bind is not None else None)
    return total, mse.detach(), (bind.detach() if bind is not None else None)
