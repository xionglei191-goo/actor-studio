"""Optional ComfyUI node for controlled intervention on an H3 video-token region."""
import torch


def intervention(hidden, layout, offsets, region, strength):
    """Flatten only time-varying channel content at fixed spatial cells. Keep packed audio/text intact."""
    if not 0 <= strength <= 1 or not offsets or min(offsets) < 0 or max(offsets) >= 64:
        raise ValueError('Expected strength in [0, 1] and tap offsets between 0 and 63')
    if strength == 0:
        return hidden
    segments = [(a, b) for a, b, kind in layout.segments if kind == 'video']
    if len(segments) != 1:
        raise ValueError('Expected a single packed target video segment')
    begin, end = segments[0]
    flat = hidden.reshape(-1, hidden.shape[-1])
    video = flat[begin:end]
    coords = layout.position_ids[begin:end].to(device=hidden.device)
    indices = [torch.unique(coords[:, i], sorted=True, return_inverse=True) for i in range(3)]
    (times, t), (heights, y), (widths, x) = indices
    num_t, h, w = len(times), len(heights), len(widths)
    if num_t * h * w != len(video) or torch.unique((t * h + y) * w + x).numel() != len(video):
        raise ValueError('A complete rectangular H3 video grid is required')
    top, bottom = h // 8, max(h // 8 + 1, h // 2)
    if region == 'lower_equal_area':
        top, bottom = h - bottom, h - top
    elif region != 'upper':
        raise ValueError('Unknown spatial region')
    select = torch.where((y >= top) & (y < bottom) & (x >= w // 4) & (x < max(w // 4 + 1, 3 * w // 4)))[0]
    taps = torch.linspace(0, hidden.shape[-1] - 1, 64, device=hidden.device).long()
    channels = taps[sorted(set(offsets))]
    values = video[select[:, None], channels[None, :]].float()
    positions = y[select] * w + x[select]
    sums = values.new_zeros(h * w, len(channels))
    sums.index_add_(0, positions, values)
    means = sums[positions] / num_t
    video[select[:, None], channels[None, :]] = torch.lerp(values, means, strength).to(video.dtype)
    return flat.reshape_as(hidden)


class ActorH3DetailIntervention:
    @classmethod
    def INPUT_TYPES(cls):
        return {'required': {'model': ('MODEL',), 'layer': ('INT', {'default': 36, 'min': 0, 'max': 127}),
                'step': ('INT', {'default': 2, 'min': 0, 'max': 127}),
                'tap_offsets': ('STRING', {'default': '0,1,2,3,4,5,6,7'}),
                'region': (['upper', 'lower_equal_area'],),
                'strength': ('FLOAT', {'default': 1.0, 'min': 0.0, 'max': 1.0})}}

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        # Reset the per-run denoising invocation counter for repeated identical queued prompts.
        return float('nan')

    RETURN_TYPES = ('MODEL',)
    FUNCTION = 'instrument'
    CATEGORY = 'Actor Studio'

    def instrument(self, model, layer, step, tap_offsets, region, strength):
        offsets = sorted({int(x.strip()) for x in tap_offsets.split(',') if x.strip()})
        if not offsets or min(offsets) < 0 or max(offsets) >= 64:
            raise ValueError('Invalid comma-separated H3 tap offsets')
        if not 0 <= layer < len(model.model.diffusion_model.blocks):
            raise ValueError('Requested H3 block is missing')
        patched = model.clone()
        index = 0

        def wrapper(args, extra):
            nonlocal index
            current = index
            index += 1
            result = extra['original_block'](args)
            if current == step:
                result = {**result, 'img': intervention(result['img'], args['layout'], offsets, region, strength)}
            return result

        patched.set_model_patch_replace(wrapper, 'dit', 'double_block', layer)
        return (patched,)


NODE_CLASS_MAPPINGS = {'ActorH3DetailIntervention': ActorH3DetailIntervention}
