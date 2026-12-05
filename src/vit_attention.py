"""Attention rollout for SmallViT; attention is not a causal explanation."""
import torch


def attention_rollout(model, images):
    """Return logits and class-token rollout over the patch grid.

    Average attention heads and include the residual connection in each layer.
    Hooks are removed even if a forward pass fails. Run in evaluation mode.
    """
    if model.training:
        raise ValueError('call model.eval() before computing attention')
    layers = []
    handles = []

    def request_weights(module, args, kwargs):
        kwargs['need_weights'] = True
        kwargs['average_attn_weights'] = False
        return args, kwargs

    def collect_weights(module, args, output):
        if output[1] is None:
            raise RuntimeError('attention weights were not returned')
        layers.append(output[1].detach())

    try:
        for layer in model.encoder.layers:
            handles.append(layer.self_attn.register_forward_pre_hook(request_weights, with_kwargs=True))
            handles.append(layer.self_attn.register_forward_hook(collect_weights))
        with torch.no_grad():
            logits = model(images)
        if len(layers) != len(model.encoder.layers):
            raise RuntimeError('did not capture every transformer layer')
        n = layers[0].shape[-1]
        identity = torch.eye(n, dtype=layers[0].dtype, device=layers[0].device).unsqueeze(0)
        rollout = identity.expand(images.shape[0], -1, -1)
        for attention in layers:
            attention = attention.mean(dim=1) + identity
            attention = attention / attention.sum(dim=-1, keepdim=True)
            rollout = attention @ rollout
        grid_size = model.image_size // model.patch_embed.kernel_size[0]
        return logits, rollout[:, 0, 1:].reshape(-1, grid_size, grid_size)
    finally:
        for handle in handles:
            handle.remove()
