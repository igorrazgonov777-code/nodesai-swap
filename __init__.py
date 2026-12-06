"""Наш свап персонажа в видео (30.10). Приём как в OpenJutsu (D3voz, лицензия MIT): SAM находит человека, H3 следит за серым манекеном
вместо него и перерисовывает только область под маской. Код свой, без их пакетов и без сети."""
import math

import torch
import torch.nn.functional as F

CHUNK = 16


def _device():
    import comfy.model_management as mm
    return mm.get_torch_device()


def usable_frames(n):
    """Самая длинная длина клипа H3 (17k + 5), которая помещается в n кадров."""
    if n < 5:
        raise ValueError(f"В клипе {n} кадров, H3 нужно хотя бы 5.")
    return (n - 5) // 17 * 17 + 5


def canvas(w, h, megapixels):
    """Размер кадра с той же формой, не больше megapixels, кратный 32. Не увеличивает."""
    scale = min(1.0, math.sqrt(megapixels * 1_000_000 / float(w * h)))
    return max(32, round(w * scale / 32) * 32), max(32, round(h * scale / 32) * 32)


def blur(x, sigma):
    """Гаусс по [B, C, H, W]."""
    if sigma <= 0:
        return x
    r = max(1, math.ceil(sigma * 3))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = (k / k.sum()).view(1, 1, -1)
    c = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="replicate"), k[:, :, None].expand(c, 1, 1, -1), groups=c)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="replicate"), k[:, :, :, None].expand(c, 1, -1, 1), groups=c)


def person_mask(m, headroom, hold):
    """Маска одного человека [N, H, W] с удержанием по времени и запасом над головой + его рост в долях кадра на каждый пиксель."""
    n, h = m.shape[:2]
    m = m.float()
    if hold:
        m = F.max_pool1d(m.flatten(1).T[None], 2 * hold + 1, stride=1, padding=hold)[0].T.reshape(m.shape)
    inside = m > 0.5
    rows = torch.arange(h, device=m.device)
    busy = inside.any(2)
    height = (torch.where(busy, rows, -1).amax(1) - torch.where(busy, rows, h).amin(1) + 1).clamp(min=0)
    top = torch.where(inside, rows.view(1, h, 1), h).amin(1, keepdim=True)
    room = (height * headroom).round().view(n, 1, 1)
    # Запас только над верхом человека (голова, волосы, поднятые руки), а не над вытянутыми в стороны руками.
    near_top = (top < h) & (top <= top.amin(2, keepdim=True) + room)
    person = inside | (near_top & (rows.view(1, h, 1) >= top - room) & (rows.view(1, h, 1) < top))
    return person, person * (height / h).view(n, 1, 1)


def main_person(packed, headroom, hold, people):
    """Из упакованных масок SAM [N, объектов, H, W/8]: самые большие люди одной маской и их рост."""
    from comfy.ldm.sam3.tracker import unpack_masks
    n = packed.shape[0]
    # По одному объекту: развернуть все сразу на длинном ролике с десятком найденных предметов — больше 100 ГБ.
    areas = torch.stack([unpack_masks(packed[:, i:i + 1]).sum() for i in range(packed.shape[1])])
    order = [i for i in areas.argsort(descending=True).tolist() if areas[i] > 0]
    union = size = None
    for i in order[:people or None]:
        person, tall = person_mask(unpack_masks(packed[:, i:i + 1])[:, 0], headroom, hold)
        union = person if union is None else union | person
        size = tall if size is None else torch.maximum(size, tall)
    if union is None:
        shape = unpack_masks(packed[:, :1]).shape[2:]
        return torch.zeros(n, *shape), torch.zeros(n, *shape)
    return union.float(), size


def all_objects(packed, hold):
    """Все найденные объекты одной маской: биты складываются, не разворачивая маски по отдельности."""
    from comfy.ldm.sam3.tracker import unpack_masks
    bits = packed[:, 0]
    for i in range(1, packed.shape[1]):
        bits = bits | packed[:, i]
    mask = unpack_masks(bits[:, None])[:, 0].float()
    if hold:
        mask = F.max_pool1d(mask.flatten(1).T[None], 2 * hold + 1, stride=1, padding=hold)[0].T.reshape(mask.shape)
    return mask


def mannequin(images, mask, size, sigma_share, device):
    """Человек становится гладкой серой фигурой той же позы: лицо и одежда не протекают в результат."""
    n, h, w = images.shape[:3]
    out = torch.empty_like(images)
    weights = torch.tensor([0.299, 0.587, 0.114], device=device).view(1, 3, 1, 1)
    for i in range(0, n, CHUNK):
        f = images[i:i + CHUNK].to(device, torch.float32).movedim(-1, 1)
        m = F.interpolate(mask[i:i + CHUNK, None].to(device, torch.float32), size=(h, w), mode="bilinear")
        tall = F.interpolate(size[i:i + CHUNK, None].to(device, torch.float32), size=(h, w), mode="nearest") * h
        luma = (f * weights).sum(1, keepdim=True)
        soft = ((tall * sigma_share - 1.0) / 7.0).clamp(0, 1)
        luma = torch.lerp(blur(luma, 1.0), blur(luma, 8.0), soft)
        grey = (0.45 + 0.45 * luma).expand(-1, 3, -1, -1)
        out[i:i + CHUNK] = torch.lerp(f, grey, m).movedim(1, -1).to(out.device, out.dtype)
    return out


def cell_mask(mask, counts, th, tw):
    """Маска кадров [N, h, w] на сетку латента H3 [1, 1, T, th/16, tw/16]: ячейка помечена, если помечен хоть один её пиксель."""
    cells = F.adaptive_max_pool2d(mask[:, None].float(), (th // 16, tw // 16))[:, 0]
    rows, at = [], 0
    for c in counts:
        rows.append(cells[at:at + c].amax(0))
        at += c
    return torch.stack(rows)[None, None]


def shot_starts(images, level=0.12):
    """Первые кадры шотов: склейка = резкий скачок среднего изменения уменьшенного кадра."""
    small = F.interpolate(images[..., :3].movedim(-1, 1).float(), size=(36, 64), mode="area")
    jump = (small[1:] - small[:-1]).abs().mean((1, 2, 3))
    return [0] + [i + 1 for i in (jump > level).nonzero()[:, 0].tolist()]


def steady_mask(m, starts):
    """Одна маска на шот: граница не ходит за героем, поэтому фон рядом с ним не переключается между исходником и перерисовкой."""
    out = m.clone()
    for a, b in zip(starts, starts[1:] + [m.shape[0]]):
        out[a:b] = m[a:b].amax(0)
    return out


def fit_audio(audio, start, seconds):
    """Звук под выбранный кусок; нет дорожки — тишина."""
    if audio is None or audio.get("waveform") is None:
        return {"waveform": torch.zeros(1, 2, round(seconds * 44100)), "sample_rate": 44100}
    sr = audio["sample_rate"]
    a, b = round(start * sr), round((start + seconds) * sr)
    wave = audio["waveform"][..., a:b]
    if wave.shape[-1] < b - a:
        wave = F.pad(wave, (0, b - a - wave.shape[-1]))
    return {"waveform": wave, "sample_rate": sr}


class NodesSwapPrepare:
    """Кусок ролика: 24 кадра/с, размер кратен 32, длина по сетке H3."""
    CATEGORY = "NodesAI/swap"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "AUDIO", "INT", "INT", "INT")
    RETURN_NAMES = ("images", "audio", "width", "height", "length")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "fps": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0}),
                             "megapixels": ("FLOAT", {"default": 0.98, "min": 0.1, "max": 2.0, "step": 0.01}),
                             "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 3600.0, "step": 0.1}),
                             "seconds": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 30.0, "step": 0.1})},
                "optional": {"audio": ("AUDIO",)}}

    def run(self, images, fps, megapixels, start, seconds, audio=None):
        total = images.shape[0] / fps - start
        if total <= 0:
            raise ValueError(f"Начало {start} с за концом ролика ({images.shape[0] / fps:.1f} с).")
        n = usable_frames(int(min(seconds, total) * 24))
        index = (start * fps + torch.arange(n) * fps / 24).round().long().clamp(max=images.shape[0] - 1)
        h, w = images.shape[1:3]
        tw, th = canvas(w, h, megapixels)
        dev = _device()
        out = torch.empty((n, th, tw, 3), dtype=torch.float32)
        for i in range(0, n, CHUNK):
            x = images[index[i:i + CHUNK]][..., :3].to(dev, torch.float32).movedim(-1, 1)
            if (h, w) != (th, tw):
                x = F.interpolate(x, size=(th, tw), mode="area" if th * tw < h * w else "bilinear")
            out[i:i + CHUNK] = x.movedim(1, -1).cpu()
        return (out, fit_audio(audio, start, n / 24), tw, th, n)


class NodesSwapPersonMask:
    """Маска главного человека из дорожки SAM3_VideoTrack и его рост."""
    CATEGORY = "NodesAI/swap"
    FUNCTION = "run"
    RETURN_TYPES = ("MASK", "MASK")
    RETURN_NAMES = ("mask", "size")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"track_data": ("SAM3_TRACK_DATA",),
                             "headroom": ("FLOAT", {"default": 0.1, "min": 0.0, "max": 1.0, "step": 0.01}),
                             "hold_frames": ("INT", {"default": 2, "min": 0, "max": 24}),
                             "people": ("INT", {"default": 1, "min": 0, "max": 16})},
                "optional": {"track_extra": ("SAM3_TRACK_DATA", {"tooltip": "То, что SAM не считает частью фигуры: лапы, обувь."})}}

    def run(self, track_data, headroom, hold_frames, people, track_extra=None):
        packed = track_data["packed_masks"]
        h, w = track_data["orig_size"]
        if packed is None:
            raise ValueError("SAM никого не нашёл: проверь слово в поле «Кого менять».")
        mask, size = main_person(packed, headroom, hold_frames, people)
        if track_extra is not None and track_extra["packed_masks"] is not None:
            mask = torch.maximum(mask.float(), all_objects(track_extra["packed_masks"], hold_frames).to(mask.device))
        mask = F.interpolate(mask[:, None].float(), size=(h, w), mode="bilinear")[:, 0]
        size = F.interpolate(size[:, None].float(), size=(h, w), mode="nearest")[:, 0]
        return (mask.cpu(), size.cpu())


class NodesSwapMannequin:
    """Видео движения: человек заменён серой фигурой, всё остальное как было."""
    CATEGORY = "NodesAI/swap"
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"images": ("IMAGE",), "mask": ("MASK",), "size": ("MASK",),
                             "blur": ("FLOAT", {"default": 0.04, "min": 0.0, "max": 0.2, "step": 0.005})}}

    def run(self, images, mask, size, blur):
        return (mannequin(images, mask, size, blur, _device()),)


class NodesSwapEditLatent:
    """Латент для перерисовки: белое по маске считается заново, остальное и звук держатся как в исходнике."""
    CATEGORY = "NodesAI/swap"
    FUNCTION = "run"
    RETURN_TYPES = ("LATENT",)

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"vae": ("VAE",), "images": ("IMAGE",), "mask": ("MASK",),
                             "grow": ("INT", {"default": 40, "min": 0, "max": 256, "tooltip": "Запас вокруг человека в пикселях маски."}),
                             "keep_audio": ("BOOLEAN", {"default": True}),
                             "mask_mode": (["moving", "shot", "whole"], {"default": "moving", "tooltip": "moving — маска за героем; shot — одна на шот; whole — перерисовать весь кадр."})},
                "optional": {"audio_vae": ("VAE",), "audio": ("AUDIO",)}}

    def run(self, vae, images, mask, grow, keep_audio, mask_mode="moving", audio_vae=None, audio=None):
        import comfy.model_management as mm
        import comfy.nested_tensor
        from comfy.ldm.minimax.model import FRAME_PER_TOKEN
        from comfy_extras.nodes_minimax_h3 import _encode_ref_audio, temporal_shape
        n, th, tw = images.shape[:3]
        if mask.shape[0] < n:
            raise ValueError(f"Масок {mask.shape[0]}, кадров {n}.")
        m = (mask[:n] > 0.5).float()
        if grow:
            dev = _device()
            r = 2 * grow + 1
            for i in range(0, n, CHUNK):
                x = m[i:i + CHUNK, None].to(dev)
                x = F.max_pool2d(F.max_pool2d(x, (r, 1), stride=1, padding=(grow, 0)), (1, r), stride=1, padding=(0, grow))
                m[i:i + CHUNK] = x[:, 0].cpu()
        if not m.any():
            raise ValueError("Маска пустая, менять нечего.")
        if mask_mode == "shot":
            m = steady_mask(m, shot_starts(images))
        elif mask_mode == "whole":
            m = torch.ones_like(m)
        _, latent_t, audio_t = temporal_shape(n)
        video = vae.encode(images[..., :3]).to(mm.intermediate_device())
        if video.shape[2] != latent_t:
            raise ValueError(f"VAE дал {video.shape[2]} латент-кадров, H3 ждёт {latent_t}.")
        counts = [FRAME_PER_TOKEN[k % 5] for k in range(latent_t)]
        video_mask = cell_mask(m, counts, th, tw).to(video.device)
        audio_latent = torch.zeros([1, 32, 2, audio_t], device=video.device)
        audio_mask = torch.ones_like(audio_latent)
        if keep_audio and audio is not None and audio_vae is not None:
            z = _encode_ref_audio(audio_vae, audio)[0].to(video.device)[..., :audio_t]
            audio_latent[..., :z.shape[-1]] = z
            audio_mask[..., :z.shape[-1]] = 0.0
        print(f"[nodesai-swap] {n} кадров {tw}x{th}, перерисовка {float(video_mask.mean()):.0%} кадра")
        return ({"samples": comfy.nested_tensor.NestedTensor((video, audio_latent)),
                 "noise_mask": comfy.nested_tensor.NestedTensor((video_mask, audio_mask))},)


class KeepNoise:
    """Шум второго сэмплера: вне маски обычный, под маской ноль (там латент уже с шумом от первого сэмплера)."""

    def __init__(self, seed, mask):
        self.seed = seed
        self.mask = mask

    def generate_noise(self, input_latent):
        import comfy.nested_tensor
        import comfy.sample
        noise = comfy.sample.prepare_noise(input_latent["samples"], self.seed)
        return comfy.nested_tensor.NestedTensor([n * (1.0 - m.to(n.device, n.dtype)) for n, m in zip(noise.unbind(), self.mask.unbind())])


class NodesSwapTail:
    """Стык двух сэмплеров. Сэмплер держит область вне маски равной своему латенту, а после первого сэмплера там шум, и он остался бы в кадре. Вне маски возвращается чистый исходник со своим шумом."""
    CATEGORY = "NodesAI/swap"
    FUNCTION = "run"
    RETURN_TYPES = ("NOISE", "LATENT")
    RETURN_NAMES = ("noise", "latent")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"clean": ("LATENT",), "partial": ("LATENT",),
                             "seed": ("INT", {"default": 7, "min": 0, "max": 0xffffffffffffffff})}}

    def run(self, clean, partial, seed):
        import comfy.nested_tensor
        mask = clean["noise_mask"]
        mixed = [p * m.to(p.device, p.dtype) + c.to(p.device, p.dtype) * (1.0 - m.to(p.device, p.dtype))
                 for p, c, m in zip(partial["samples"].unbind(), clean["samples"].unbind(), mask.unbind())]
        return (KeepNoise(seed, mask), {**partial, "samples": comfy.nested_tensor.NestedTensor(mixed), "noise_mask": mask})


NODE_CLASS_MAPPINGS = {"NodesSwapPrepare": NodesSwapPrepare, "NodesSwapPersonMask": NodesSwapPersonMask,
                       "NodesSwapMannequin": NodesSwapMannequin, "NodesSwapEditLatent": NodesSwapEditLatent,
                       "NodesSwapTail": NodesSwapTail}
NODE_DISPLAY_NAME_MAPPINGS = {"NodesSwapPrepare": "Свап: кусок ролика", "NodesSwapPersonMask": "Свап: маска человека",
                              "NodesSwapMannequin": "Свап: серый манекен", "NodesSwapEditLatent": "Свап: латент перерисовки",
                              "NodesSwapTail": "Свап: стык сэмплеров"}
