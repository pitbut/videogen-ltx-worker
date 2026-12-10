"""RunPod Serverless воркер: LTX-2.5 distilled (Lightricks) — текст→видео и картинка→видео со звуком.

Лицензия весов: LTX-2.x Community License (бесплатно при выручке < $10 млн/год), см. LICENSE-2_x.
Вход совпадает с воркером Wan: mode, prompt, negative_prompt, width, height, num_frames (8k+1),
seed, image_b64, callback_url. Плюс раскадровка: mode=images (кадры FLUX.2 klein 4B, Apache 2.0)
и mode=kf (видео от first_b64 к last_b64). steps игнорируется: distilled-модель работает за 8 фиксированных шагов.
"""
import base64, io, os, tempfile, time, traceback

VOL = "/runpod-volume"
# Global volume (RunPod) — объектное хранилище без блокировок и атомарного rename, поэтому кэш
# Hugging Face держим на локальном диске контейнера, а на том кладём готовую копию весов.
LOCAL = "/models"
GV_DIR = os.path.join(VOL, "ltx-2.5-diffusers")
GV_DONE = os.path.join(GV_DIR, ".complete")
os.environ.setdefault("HF_HOME", f"{LOCAL}/hf")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import shutil, threading

import requests

LOG_URL = os.environ.get("LOG_URL")   # сайт принимает журнал: логи RunPod нашему ключу недоступны


def log(msg: str):
    print(f"[worker] {msg}", flush=True)
    if LOG_URL:
        try:
            requests.post(LOG_URL, data=f"{os.environ.get('RUNPOD_POD_ID', '?')}: {msg}".encode(), timeout=10)
        except Exception:
            pass


def sysinfo() -> str:
    du = shutil.disk_usage(VOL) if os.path.isdir(VOL) else None
    mem = {l.split(':')[0]: int(l.split()[1]) // 2**20 for l in open('/proc/meminfo') if l.startswith(('MemTotal', 'MemAvailable'))}
    try:   # реальный лимит контейнера (cgroup), а не память всей машины
        lim = open("/sys/fs/cgroup/memory.max").read().strip()
        cur = int(open("/sys/fs/cgroup/memory.current").read()) / 2**30
        cg = f"контейнер {cur:.0f}/{'∞' if lim == 'max' else f'{int(lim) / 2**30:.0f}'} ГБ, "
    except Exception:
        cg = ""
    return (cg + f"volume {'нет' if not du else f'{du.used / 2**30:.0f}/{du.total / 2**30:.0f} ГБ'}, "
            f"RAM {mem.get('MemAvailable')}/{mem.get('MemTotal')} ГБ, "
            f"/tmp свободно {shutil.disk_usage('/tmp').free / 2**30:.0f} ГБ")


# Падения на уровне C/CUDA (segfault) не дают Python-исключения: faulthandler пишет стек в файл
# на Volume, а следующий запуск отправляет его в журнал сайта.
import faulthandler
CRASH = os.path.join(VOL if os.path.isdir(VOL) else "/tmp", f"crash-{os.environ.get('RUNPOD_POD_ID', 'x')}.log")
if os.path.exists(CRASH) and os.path.getsize(CRASH):
    log("ПРОШЛЫЙ ЗАПУСК УПАЛ:\n" + open(CRASH, errors="replace").read()[-6000:])
_crash_f = open(CRASH, "w")
faulthandler.enable(file=_crash_f, all_threads=False)

try:
    log("старт: " + sysinfo())
    import runpod
    import torch
    from diffusers import Flux2KleinPipeline, LTX2ConditionPipeline, LTX2ImageToVideoPipeline, LTX2Pipeline
    from diffusers.pipelines.ltx2.pipeline_ltx2_condition import LTX2VideoCondition
    from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES
    from diffusers.utils import encode_video
    from huggingface_hub import snapshot_download
    from PIL import Image
    log(f"GPU {torch.cuda.get_device_name(0)}, импорты ок")

    REPO = os.environ.get("MODEL_ID", "Lightricks/LTX-2.5-Diffusers")
    FPS = 24.0

    t0 = time.time()
    # В репозитории лишнее: dev-трансформер, дубли шардов (index ссылается на 4-шардовый трансформер и
    # 2-шардовые connectors), prompt-enhancer, LoRA, апскейлеры. Качаем только нужное (~66 ГБ из ~170).
    IGNORE = ["transformer_full/*", "transformer/*-of-00008.safetensors", "connectors/diffusion_pytorch_model.safetensors",
              "prompt_enhancer/*", "*lora*", "latent_upsampler/*", "temporal_latent_upsampler/*"]
    _done = threading.Event()

    def _progress():
        while not _done.wait(60):
            du = shutil.disk_usage(LOCAL if os.path.isdir(LOCAL) else "/").used / 2**30
            log(f"загрузка весов, {time.time() - t0:.0f} с, локальный диск занят {du:.0f} ГБ: " + sysinfo())
    threading.Thread(target=_progress, daemon=True).start()
    # Чтение с Global volume (объектное хранилище) медленное: ~19 мин на 66 ГБ против ~30 с скачивания
    # с Hugging Face на локальный диск. Поэтому основной путь — HF → /models, том — запасной.
    local = os.path.join(LOCAL, "ltx-2.5-diffusers")
    try:
        path = snapshot_download(REPO, token=os.environ.get("HF_TOKEN"), ignore_patterns=IGNORE, local_dir=local)
    except Exception as e:
        if not os.path.exists(GV_DONE):
            raise
        log(f"HF недоступен ({e!r:.300}), беру веса с тома (медленно)")
        path = GV_DIR
    # Кадры раскадровки: FLUX.2 klein 4B (Apache 2.0) — рисует с нуля и по опорным картинкам, ~16 ГБ
    KLEIN = os.environ.get("IMAGE_MODEL_ID", "black-forest-labs/FLUX.2-klein-4B")
    kpath = snapshot_download(KLEIN, token=os.environ.get("HF_TOKEN"), local_dir=os.path.join(LOCAL, "flux2-klein"),
                              ignore_patterns=["flux-2-klein-4b.safetensors", "*.jpg"])
    _done.set()
    log(f"веса готовы ({path}) за {time.time() - t0:.0f} с: " + sysinfo())

    vram = torch.cuda.get_device_properties(0).total_memory / 2**30
    # Загрузка в RAM (~65 ГБ bf16) упирается в лимит памяти контейнера (SIGKILL без ошибки, проверено
    # на RTX PRO 6000). Поэтому на картах >= 70 ГБ веса грузятся сразу в видеопамять.
    ON_GPU = vram >= 70 and os.environ.get("OFFLOAD") != "1"
    t2v = LTX2Pipeline.from_pretrained(path, torch_dtype=torch.bfloat16, prompt_enhancer=None,
                                       **({"device_map": "cuda"} if ON_GPU else {}))
    log(f"конвейер загружен ({'GPU' if ON_GPU else 'RAM'}) за {time.time() - t0:.0f} с: " + sysinfo())
    if vram < 90:
        # < 90 ГБ: трансформер храним в fp8, считаем в bf16 — вдвое меньше памяти
        t2v.transformer.enable_layerwise_casting(storage_dtype=torch.float8_e4m3fn, compute_dtype=torch.bfloat16)
    t2v.vae.enable_tiling()
    # from_pipe() заново приводит все модули к одному dtype — на 96 ГБ это OOM, а fp8-хранение ломает.
    # Собираем второй конвейер из тех же объектов, без копий и преобразований.
    import inspect
    _need = set(inspect.signature(LTX2ImageToVideoPipeline.__init__).parameters) - {"self"}
    i2v = LTX2ImageToVideoPipeline(**{k: v for k, v in t2v.components.items() if k in _need})
    _need = set(inspect.signature(LTX2ConditionPipeline.__init__).parameters) - {"self"}
    kfp = LTX2ConditionPipeline(**{k: v for k, v in t2v.components.items() if k in _need})
    img_pipe = Flux2KleinPipeline.from_pretrained(kpath, torch_dtype=torch.bfloat16,
                                                  **({"device_map": "cuda"} if ON_GPU else {}))
    log(f"FLUX.2 klein загружен за {time.time() - t0:.0f} с")
    OFFLOAD = not ON_GPU
    _active = [None]


    def pick(pipe):
        """Конвейеры делят веса; хуки выгрузки на CPU ставим на тот, что нужен сейчас."""
        if OFFLOAD and _active[0] is not pipe and pipe is not img_pipe:
            pipe.enable_model_cpu_offload()
            _active[0] = pipe
        return pipe


    if OFFLOAD:
        img_pipe.enable_model_cpu_offload()
        pick(t2v)
        mode_info = "cpu-offload"
    else:
        mode_info = "full-gpu" + (" fp8" if vram < 90 else " bf16")
    log(f"готов за {time.time() - t0:.0f} с, GPU {torch.cuda.get_device_name(0)} {vram:.0f} ГБ, {mode_info}")
    log("перенос на GPU / запуск обработчика")
except BaseException as e:
    import traceback
    log("ОШИБКА ЗАПУСКА: " + "".join(traceback.format_exception(e))[-6000:])
    raise


# distilled: CFG/STG/modality-guidance выключены — один проход модели на шаг
DISTILLED = dict(sigmas=DISTILLED_SIGMA_VALUES, guidance_scale=1.0, audio_guidance_scale=1.0,
                 stg_scale=0.0, audio_stg_scale=0.0, modality_scale=1.0, audio_modality_scale=1.0)


def b64img(s: str, w: int, h: int) -> "Image.Image":
    from PIL import ImageOps
    im = Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
    return ImageOps.fit(im, (w, h), Image.LANCZOS)


def jpeg_b64(im) -> str:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92)
    return base64.b64encode(b.getvalue()).decode()


def make_images(inp):
    """Кадры раскадровки по очереди. refs: [{"out": k}] — кадр k из этого же задания, [{"b64": ...}] — картинка.
    С опорными картинками klein сохраняет героев и стиль, без них — рисует с нуля."""
    t = time.time()
    w = int(inp.get("width", 1280)) // 16 * 16
    h = int(inp.get("height", 704)) // 16 * 16
    outs = []
    for fr in inp["frames"][:24]:
        refs = []
        for r in (fr.get("refs") or [])[:4]:
            if "out" in r and 0 <= int(r["out"]) < len(outs):
                refs.append(outs[int(r["out"])])
            elif r.get("b64"):
                refs.append(b64img(r["b64"], w, h))
        g = torch.Generator("cpu").manual_seed(int(fr.get("seed", 0)))
        im = img_pipe(prompt=fr["prompt"], image=refs or None, width=w, height=h, num_inference_steps=4,
                      guidance_scale=1.0, generator=g).images[0]
        outs.append(im)
    secs = round(time.time() - t, 1)
    log(f"images {w}x{h} x{len(outs)} — {secs} с, пик {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")
    return {"images": [jpeg_b64(im) for im in outs], "seconds": secs}


def handler(job):
    inp = job["input"]
    if inp.get("mode") == "images":
        torch.cuda.reset_peak_memory_stats()
        try:
            return make_images(inp)
        except Exception as e:
            log("ОШИБКА кадров: " + traceback.format_exc()[-4000:])
            return {"error": f"{type(e).__name__}: {e}"[:500]}
        finally:
            torch.cuda.empty_cache()
    t = time.time()
    stage = "подготовка"
    torch.cuda.reset_peak_memory_stats()
    try:
        w = int(inp.get("width", 1280)) // 32 * 32
        h = int(inp.get("height", 704)) // 32 * 32
        frames = int(inp.get("num_frames", 121))
        frames = max(9, min(241, (frames - 1) // 8 * 8 + 1))
        g = torch.Generator("cpu").manual_seed(int(inp.get("seed", 0)))
        kw = dict(prompt=inp["prompt"], height=h, width=w, num_frames=frames, frame_rate=FPS, generator=g,
                  output_type="np", return_dict=False, **DISTILLED)
        stage = "генерация"
        if inp.get("mode") == "kf":
            # сцена раскадровки: от первого кадра к последнему (последний необязателен)
            conds = [LTX2VideoCondition(frames=b64img(inp["first_b64"], w, h), index=0, strength=1.0)]
            if inp.get("last_b64"):
                conds.append(LTX2VideoCondition(frames=b64img(inp["last_b64"], w, h), index=-1, strength=1.0))
            pipe = pick(kfp)
            video, audio = pipe(conditions=conds, **kw)
        elif inp.get("mode") == "i2v":
            img = Image.open(io.BytesIO(base64.b64decode(inp["image_b64"]))).convert("RGB").resize((w, h))
            pipe = pick(i2v)
            video, audio = pipe(image=img, **kw)
        else:
            pipe = pick(t2v)
            video, audio = pipe(**kw)
        stage = "кодирование mp4"
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            encode_video(video[0], fps=FPS, audio=audio[0].float().cpu(),
                         audio_sample_rate=pipe.vocoder.config.output_sampling_rate, output_path=f.name)
            data = open(f.name, "rb").read()
        secs = round(time.time() - t, 1)
        log(f"{inp.get('mode')} {w}x{h} {frames}f — {secs} с, {len(data) // 1024} КБ, "
            f"пик {torch.cuda.max_memory_allocated() / 2**30:.1f} ГБ")
        cb = inp.get("callback_url")
        if cb:
            for attempt in range(3):
                try:
                    r = requests.post(cb, data=data, headers={"Content-Type": "video/mp4"}, timeout=120)
                    if r.status_code < 300:
                        return {"uploaded": True, "seconds": secs}
                    print("[worker] callback", r.status_code, r.text[:200], flush=True)
                    if r.status_code in (403, 409):
                        break
                except Exception as e:
                    print("[worker] callback error", repr(e), flush=True)
                time.sleep(3)
        return {"uploaded": False, "seconds": secs, "video_b64": base64.b64encode(data).decode()}
    except Exception as e:
        log("ОШИБКА задания: " + traceback.format_exc()[-4000:])
        mem = f"{torch.cuda.max_memory_allocated() / 2**30:.1f}/{vram:.0f} ГБ"
        return {"error": f"[{stage}, {mode_info}, пик {mem}] {type(e).__name__}: {e}"[:500]}
    finally:
        torch.cuda.empty_cache()


runpod.serverless.start({"handler": handler})
