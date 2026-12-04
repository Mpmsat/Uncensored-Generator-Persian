#!/usr/bin/env bash
# ЯДРО + ИНТЕРФЕЙС: сервер в фоне и браузер; внешний API (/api/txt2img, /api/img2img, /api/docs) выключен.
# Остановить: ./stop.command
cd "$(dirname "$0")"
MODE=ui exec ./start.command "$@"
