#!/usr/bin/env bash
# ЗАПУСК ВСЕГО СЕРВИСА: поднимает сервер в фоне, ждёт, пока модель ляжет в память (прогрев),
# и открывает браузер. Можно запускать двойным кликом из Finder или ./start.command из терминала.
#   ./start.command        ядро + API + интерфейс      (MODE=full, по умолчанию)
#   ./start-api.command    ядро + API, без интерфейса   (MODE=api,  браузер не открывается)
#   ./start-ui.command     ядро + интерфейс, внешний API выключен (MODE=ui)
# Остановить любой режим: ./stop.command
cd "$(dirname "$0")"

MODE="${MODE:-full}"
case "$MODE" in full|api|ui) ;; *) printf '\033[1;31m%s\033[0m\n' "MODE должен быть full, api или ui (получено: $MODE)" >&2; exit 1;; esac
PORT="${PORT:-8188}"
URL="http://127.0.0.1:$PORT"
PIDFILE=".server.pid"
LOG="logs/server.log"
mkdir -p logs output input

say_() { printf '\033[1;32m%s\033[0m\n' "$*"; }
err_() { printf '\033[1;31m%s\033[0m\n' "$*" >&2; }
status_() { curl -s -m 2 "$URL/api/status" 2>/dev/null; }

if [[ -x .venv/bin/python ]]; then :; else err_ "Нет .venv — сначала запусти ./install.sh"; exit 1; fi

missing=0
for f in models/diffusion_models/qwen-image-2.1-UC-*.gguf models/text_encoders/qwen3vl_8b_*.safetensors models/vae/qwen_image_2.1_vae_bf16.safetensors; do
  compgen -G "$f" >/dev/null || { err_ "Не найдена модель: $f"; missing=1; }
done
if [[ $missing -eq 1 ]]; then
  err_ "Скачай модели: ./download_models.sh  (если загрузка ещё идёт — дождись её)"
  exit 1
fi
if ls models/*/*.aria2 >/dev/null 2>&1; then
  err_ "Модели ещё докачиваются (есть файлы *.aria2). Дождись окончания ./download_models.sh"
  exit 1
fi

open_ui_() { [[ "$MODE" == "api" ]] || open "$URL" 2>/dev/null || true; }

# Уже запущен?
if [[ -n "$(status_)" ]]; then
  say_ "Сервис уже работает: $URL  (режим: $(status_ | sed -nE 's/.*"mode": ?"([a-z]+)".*/\1/p'))"
  say_ "Сменить режим: ./stop.command, потом снова запуск."
  open_ui_
  exit 0
fi

case "$MODE" in
  full) say_ "Запускаю ядро + API + интерфейс (лог: $LOG)…";;
  api)  say_ "Запускаю ядро + API без интерфейса (лог: $LOG)…";;
  ui)   say_ "Запускаю ядро + интерфейс, внешний API выключен (лог: $LOG)…";;
esac
nohup ./run.sh --mode "$MODE" "$@" > "$LOG" 2>&1 &
echo $! > "$PIDFILE"

for i in $(seq 1 180); do
  [[ -n "$(status_)" ]] && break
  if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
    err_ "Сервер упал при старте. Последние строки лога:"; tail -20 "$LOG"; rm -f "$PIDFILE"; exit 1
  fi
  sleep 1
done
[[ -n "$(status_)" ]] || { err_ "Сервер не ответил за 3 минуты, смотри $LOG"; exit 1; }
say_ "Сервер поднят: $URL"
open_ui_

# Прогрев делает сам сервер (загружает модель, энкодер и VAE в память и делает крошечную генерацию).
# Ждём, пока он отчитается ready, чтобы первая настоящая генерация шла с полной скоростью.
if [[ " $* " != *" --no-warmup "* ]]; then
  say_ "Прогреваю модель (загрузка ~15 ГБ в память, это займёт минуту-другую)…"
  for i in $(seq 1 600); do
    s="$(status_)"
    if printf '%s' "$s" | grep -qE '"ready": ?true'; then break; fi
    if ! kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then err_ "Сервер упал во время прогрева, смотри $LOG"; tail -20 "$LOG"; exit 1; fi
    sleep 1
  done
  if printf '%s' "$(status_)" | grep -qE '"ready": ?true'; then
    say_ "Модель в памяти. Готово к генерации."
  else
    err_ "Прогрев не закончился за 10 минут — сервер работает, смотри $LOG"
  fi
fi

case "$MODE" in
  full) say_ "Интерфейс: $URL      API и его описание: $URL/api/docs";;
  api)  say_ "API и его описание: $URL/api/docs   (интерфейс в этом режиме выключен)";;
  ui)   say_ "Интерфейс: $URL      (внешний API в этом режиме выключен)";;
esac
say_ "Из терминала: ./generate.py \"описание картинки\"   |   с фото: ./generate.py \"что сделать\" --image фото.jpg"
say_ "Остановить всё: ./stop.command"
