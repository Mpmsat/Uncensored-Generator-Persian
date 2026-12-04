#!/usr/bin/env bash
# Скачивает модели Qwen-Image 2.1 Uncensored (GGUF) в ./models.
# Безопасно перезапускать: докачивает прерванные файлы, готовые пропускает.
# Если установлен aria2c (brew install aria2) — качает в 16 потоков, это в разы быстрее.
#
#   ./download_models.sh                 # Q4_K_M + int8 текст-энкодер (рекомендуется)
#   QUANT=Q8_0 ./download_models.sh      # другой квант: Q4_0 Q4_K_M Q5_K_M Q6_K Q8_0 BF16
#   TE=bf16 ./download_models.sh         # текст-энкодер в bf16 (17.5 ГБ, нужно много памяти)
set -euo pipefail
cd "$(dirname "$0")"

BASE="https://huggingface.co/abenzerps/Qwen-Image-2.1-Uncensored-GGUF/resolve/main"
QUANT="${QUANT:-Q4_K_M}"
TE="${TE:-int8_convrot}"
CONNS="${CONNS:-16}"

FILES=(
  "vae/qwen_image_2.1_vae_bf16.safetensors|models/vae/qwen_image_2.1_vae_bf16.safetensors"
  "qwen-image-2.1-UC-${QUANT}.gguf|models/diffusion_models/qwen-image-2.1-UC-${QUANT}.gguf"
  "text_encoders/qwen3vl_8b_${TE}.safetensors|models/text_encoders/qwen3vl_8b_${TE}.safetensors"
)

remote_size() {
  curl -sIL "$BASE/$1" | tr -d '\r' | awk 'tolower($1)=="content-length:"{s=$2} END{print s+0}'
}

dl() {
  local remote="$1" local_path="$2"
  mkdir -p "$(dirname "$local_path")"
  local want have=0
  want="$(remote_size "$remote")"
  [[ -f "$local_path" ]] && have="$(stat -f %z "$local_path")"
  if [[ "$want" -gt 0 && "$have" -eq "$want" && ! -f "$local_path.aria2" ]]; then
    echo "✔ уже скачан: $local_path ($((have/1048576)) МБ)"
    return 0
  fi
  echo "⬇ $remote  →  $local_path  ($((have/1048576)) / $((want/1048576)) МБ)"
  if command -v aria2c >/dev/null 2>&1; then
    # Файл, начатый curl'ом (без .aria2), aria2 докачать не сможет — убираем частичный файл
    if [[ -f "$local_path" && ! -f "$local_path.aria2" ]]; then rm -f "$local_path"; fi
    aria2c -c -x "$CONNS" -s "$CONNS" -k 4M --file-allocation=none \
           --retry-wait=5 --max-tries=0 --summary-interval=15 --console-log-level=warn \
           -d "$(dirname "$local_path")" -o "$(basename "$local_path")" "$BASE/$remote"
  else
    curl -L -C - --retry 30 --retry-delay 5 --retry-all-errors --progress-bar \
         -o "$local_path" "$BASE/$remote"
  fi
  echo
}

for pair in "${FILES[@]}"; do
  dl "${pair%%|*}" "${pair##*|}"
done

echo "Проверка SHA256..."
curl -sSL "$BASE/SHA256SUMS" -o models/SHA256SUMS || true
ok=1
for pair in "${FILES[@]}"; do
  remote="${pair%%|*}"; local_path="${pair##*|}"
  expected="$(grep -E "[[:space:]]\*?(\./)?${remote}\$" models/SHA256SUMS 2>/dev/null | awk '{print $1}' | head -1 || true)"
  if [[ -z "$expected" ]]; then
    echo "  ? нет эталонной суммы для $remote — пропускаю"
    continue
  fi
  actual="$(shasum -a 256 "$local_path" | awk '{print $1}')"
  if [[ "$actual" == "$expected" ]]; then
    echo "  ✔ $local_path"
  else
    echo "  ✘ $local_path: сумма не совпала (файл битый, удали его и запусти скрипт снова)"
    ok=0
  fi
done
[[ $ok -eq 1 ]] && echo "Готово: все модели на месте." || exit 1
