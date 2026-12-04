#!/usr/bin/env bash
# Установка/обновление окружения: venv + PyTorch (Metal) + зависимости ядра и сервера.
# Повторный запуск безопасен. Модели качает отдельный ./download_models.sh
# Сеть тут медленная: большие колёса (torch ~200 МБ) могут качаться долго.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-/opt/homebrew/bin/python3.13}"
[[ -x "$PY" ]] || PY="$(command -v python3.13 || command -v python3.12 || command -v python3)"
echo "Python: $PY ($("$PY" --version))"

[[ -x .venv/bin/python ]] || "$PY" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install torch torchvision
.venv/bin/pip install -r requirements.txt

mkdir -p models/diffusion_models models/text_encoders models/vae models/loras output input logs
.venv/bin/python -c "import torch; print('torch', torch.__version__, '| MPS:', torch.backends.mps.is_available())"
.venv/bin/python -c "import engine; engine.bootstrap(); import comfy.model_management as mm; print('ядро comfy', __import__('comfyui_version').__version__, '| устройство:', mm.get_torch_device())"
echo "Окружение готово. Дальше: ./download_models.sh, потом ./start.command"
