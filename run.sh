#!/usr/bin/env bash
# Сервер в foreground (для отладки; Ctrl+C останавливает). Обычно используй ./start.command
# Открой http://127.0.0.1:8188 в браузере или используй ./generate.py
set -euo pipefail
cd "$(dirname "$0")"

if [[ ! -x .venv/bin/python ]]; then
  echo "Нет .venv — сначала выполни ./install.sh" >&2; exit 1
fi
for f in models/diffusion_models/qwen-image-2.1-UC-*.gguf models/text_encoders/qwen3vl_8b_*.safetensors models/vae/qwen_image_2.1_vae_bf16.safetensors; do
  compgen -G "$f" > /dev/null || { echo "Не найдено: $f — запусти ./download_models.sh" >&2; exit 1; }
done
if ls models/*/*.aria2 >/dev/null 2>&1; then
  echo "Модели ещё докачиваются (есть файлы *.aria2). Дождись окончания ./download_models.sh" >&2
  echo "Обойти проверку (только если знаешь, что делаешь): SKIP_MODEL_CHECK=1 ./run.sh" >&2
  [[ "${SKIP_MODEL_CHECK:-0}" == "1" ]] || exit 1
fi

# Операции, которых нет в Metal, тихо уезжают на CPU вместо падения
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Лимит аллокатора Metal: ~90% от рекомендуемого рабочего набора (на 24 ГБ это ~16 ГиБ).
# Без лимита PyTorch разрешает до 30 ГиБ и машина уходит в своп на VAE decode; с лимитом
# ядро получает OOM и штатно переходит на тайловый VAE (см. engine/mps_fix.py).
export PYTORCH_MPS_LOW_WATERMARK_RATIO="${PYTORCH_MPS_LOW_WATERMARK_RATIO:-0.8}"
export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.9}"

# Полезные флаги (передаются как есть в server.py, см. ./server.py --help):
#   ./run.sh --use-split-cross-attention --disable-smart-memory   # если картинки чёрные/шум
#   ./run.sh --cpu-vae                                            # грубый обход, если фикс VAE для Metal вдруг не сработал
#   ./run.sh --disable-smart-memory                               # если не хватает памяти
#   ./run.sh --no-warmup                                          # не прогревать модель при старте

PORT="${PORT:-8188}"
HOST="${HOST:-127.0.0.1}"
exec .venv/bin/python server.py --host "$HOST" --port "$PORT" \
  --models-dir "$PWD/models" --output-dir "$PWD/output" --input-dir "$PWD/input" "$@"
