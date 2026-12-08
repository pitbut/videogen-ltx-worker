# RunPod Serverless воркер LTX-2.5 (видео + звук). Веса (~66 ГБ, gated) качаются при первом старте
# на Network Volume (/runpod-volume/hf); нужен HF_TOKEN с принятой лицензией LTX-2.x Community.
# CUDA 12.8: нужна для Blackwell (RTX 5090 / RTX PRO 6000) — в EU-RO-1 других больших карт почти нет
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HUB_ENABLE_HF_TRANSFER=1
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /models
WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install -c constraints.txt -r requirements.txt \
 && python -c "import torch; assert torch.__version__.startswith('2.8.0'), torch.__version__" \
 && python -c "from diffusers import LTX2Pipeline, LTX2ImageToVideoPipeline; from diffusers.utils import encode_video; from diffusers.pipelines.ltx2.utils import DISTILLED_SIGMA_VALUES; import av, runpod; print('imports ok')"
COPY handler.py .
CMD ["python", "-u", "handler.py"]
