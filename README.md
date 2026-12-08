# videogen-ltx-worker

RunPod Serverless воркер для video.robutpit.com: **LTX-2.5 distilled** (Lightricks) — текст→видео и картинка→видео
**со звуком** (речь, эффекты) через diffusers. Веса: `Lightricks/LTX-2.5-Diffusers` (gated, нужен `HF_TOKEN`),
качаются на Network Volume `/runpod-volume/hf` (~66 ГБ).

Лицензия весов: [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x) —
бесплатно для организаций с выручкой < $10 млн/год; запрещены дипфейки без согласия (Attachment A);
сгенерированное видео должно помечаться как созданное ИИ. Код этого репозитория — MIT.
