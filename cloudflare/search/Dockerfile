# DT ARCHIVE text search — CPU-only torch, text tower only (~0.5 GB weights)
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 BUNDLE=/app/bundle PIP_NO_CACHE_DIR=1
WORKDIR /app
# torch + torchvision pinned as a matched CPU pair; constraints stop open_clip from upgrading them.
RUN pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu \
 && printf 'torch==2.5.1\ntorchvision==0.20.1\n' > /tmp/pins.txt \
 && pip install -c /tmp/pins.txt --extra-index-url https://download.pytorch.org/whl/cpu \
        open_clip_torch==3.3.0 fastapi==0.115.6 uvicorn==0.34.0 "numpy<2.3" ftfy regex \
 && python -c "import torch, torchvision, open_clip; print('OK', torch.__version__, torchvision.__version__, open_clip.__version__)"
COPY textenc.py app.py ./
COPY bundle/ ./bundle/
# fail the build if the encoder can't load
RUN python -c "from pathlib import Path; from textenc import TextEncoder; v=TextEncoder(Path('bundle/text_tower.pt')).embed('test'); print('encoder OK', v.shape)"
EXPOSE 8080
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--workers", "1"]
