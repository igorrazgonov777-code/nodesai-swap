# nodesai-swap

Свап персонажа в видео для ComfyUI на MiniMax H3: берёшь своё видео и заменяешь человека в нём на любого героя. Локально и бесплатно.

*Character swap in video for ComfyUI with MiniMax H3 — English below.*

![Схема воркфлоу](images/01_swap_singularity.png)

## Как это работает

1. **SAM 3.1** находит человека на каждом кадре.
2. Человека заливают гладким **серым манекеном**: движение остаётся, лица, одежды и причёски нет.
3. **MiniMax H3 Singularity** смотрит на манекен, на лист персонажа и на первый кадр и рисует героя поверх манекена. Перерисовывается только область под маской, остальной кадр остаётся исходным.

## Ноды

| Нода | В меню | Что делает |
|---|---|---|
| `NodesSwapPrepare` | Свап: кусок ролика | вырезает кусок (старт, секунды), подгоняет размер под мегапиксели, отдаёт кадры, звук и частоту кадров |
| `NodesSwapPersonMask` | Свап: маска человека | маска человека из трека SAM; запас вокруг (`headroom`), вторая дорожка для рук |
| `NodesSwapMannequin` | Свап: серый манекен | заливает человека серым по точной маске, `blur` смягчает край |
| `NodesSwapEditLatent` | Свап: латент перерисовки | латент для H3: кадры с манекеном, маска с запасом, звук куска |
| `NodesSwapTail` | Свап: стык сэмплеров | между двумя сэмплерами возвращает вне маски чистый исходник, чтобы там не осталось шума |

## Установка

Нужен **ComfyUI 0.45.0 или новее**: в нём уже есть MiniMax H3 и SAM 3. Других пакетов не нужно.

```
cd ComfyUI/custom_nodes
git clone https://github.com/igorrazgonov777-code/nodesai-swap
```

Перезапустите ComfyUI. Ноды появятся в поиске по слову «Свап».

## Модели

| Файл | Папка |
|---|---|
| `Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors` | `models/diffusion_models` |
| `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` | `models/text_encoders` |
| `minimax_h3_video_vae_int8_convrot.safetensors` | `models/vae` |
| `minimax_h3_audio_vae_fp32.safetensors` | `models/vae` |
| `sam3.1_multiplex_fp16.safetensors` | `models/checkpoints` |
| для варианта с Pika: `pika_h3_flex_ref2va_comfy_bf16.safetensors` | `models/loras/minimax_h3/pika` |
| для варианта с Pika: `H3_speed_slider_fos_1.1.safetensors` | `models/loras` |

## Воркфлоу

Перетащите файл из папки `workflows` на холст ComfyUI.

- `01_swap_singularity.json` — основной свап на Singularity 1.3, 8 шагов.
- `02_swap_singularity_pika.json` — то же с лорой Pika и speed slider, 6 шагов, качество меха и рук выше.
- `03_first_frame_h3_image.json` — первый кадр: герой в позе человека из исходника (H3 Image).

Советы:
- Исходник до 1 Мп (вертикаль 768×1366). Нода не увеличивает кадр.
- Один проход — до ~14 с. Длинное видео режьте: последний кадр части 1 = первый кадр части 2.
- Перед генерацией проверьте маску: подключите Preview Image к манекену и запустите только его.
- На 16 ГБ видеопамяти модель частично держится в оперативной памяти, нужно 64 ГБ ОЗУ. На слабой карте ставьте 0,6 Мп.

## Благодарность

Приём «SAM + серый манекен + перерисовка по маске» взят из проекта **OpenJutsu** (автор D3voz, лицензия MIT). Код этого пакета написан заново, их пакеты не нужны.

## Лицензия

MIT, см. [LICENSE](LICENSE). Лицензии моделей (MiniMax H3, SAM 3.1, Pika) отдельные, проверьте их перед коммерческим использованием.

---

## English

Character swap in video for ComfyUI using MiniMax H3. SAM 3.1 tracks the person, the person is replaced by a smooth grey mannequin, and MiniMax H3 Singularity redraws the hero from a character sheet and a first frame only inside the mask.

**Install:** ComfyUI 0.45.0+ (has MiniMax H3 and SAM 3 built in), then

```
cd ComfyUI/custom_nodes
git clone https://github.com/igorrazgonov777-code/nodesai-swap
```

Restart ComfyUI and drag a file from `workflows/` onto the canvas. Model files and folders are listed in the table above. Node titles are in Russian; class names start with `NodesSwap`.

The technique (SAM + grey mannequin + masked re-render) comes from **OpenJutsu** by D3voz (MIT). This code is an independent implementation. License: MIT. Model licenses are separate.
