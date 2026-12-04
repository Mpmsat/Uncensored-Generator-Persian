#!/usr/bin/env bash
# ОСТАНОВКА ВСЕГО СЕРВИСА: гасит сервер и выгружает модель из памяти.
cd "$(dirname "$0")"
PORT="${PORT:-8188}"
PIDFILE=".server.pid"
stopped=0

pids=""
if [[ -f "$PIDFILE" ]]; then
  pid="$(cat "$PIDFILE")"
  if kill -0 "$pid" 2>/dev/null; then
    pids="$pid $(pgrep -P "$pid" 2>/dev/null | tr '\n' ' ')"   # run.sh + дочерний python
  fi
  rm -f "$PIDFILE"
fi
# На всякий случай: кто бы ни слушал наш порт (в том числе запущенный через ./run.sh вручную)
listener="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null | tr '\n' ' ')"
pids="$pids $listener"

for p in $pids; do
  kill -TERM "$p" 2>/dev/null && stopped=1
done

for i in $(seq 1 30); do
  alive=0
  for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
  [[ $alive -eq 0 ]] && break
  sleep 0.5
done
for p in $pids; do
  if kill -0 "$p" 2>/dev/null; then kill -KILL "$p" 2>/dev/null; echo "Пришлось убить принудительно ($p)."; fi
done

if [[ $stopped -eq 1 ]]; then
  printf '\033[1;32m%s\033[0m\n' "Сервер остановлен, модель выгружена из памяти."
else
  echo "Сервер и так не был запущен."
fi
