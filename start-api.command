#!/usr/bin/env bash
# ЯДРО + API без интерфейса: сервер в фоне, браузер не открывается. Описание API: http://127.0.0.1:8188/api/docs
# Остановить: ./stop.command
cd "$(dirname "$0")"
MODE=api exec ./start.command "$@"
