"""Project entry point: python run.py --help."""
from __future__ import annotations

import argparse
import importlib
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

MODULE_COMMANDS = {
    "collect": ("collect", "Индексировать статьи УК РФ или папку PDF"),
    "search": ("search", "Найти статьи УК РФ или фрагменты PDF"),
    "evaluate": ("evaluate", "Оценить поиск по вопросам УК РФ"),
    "experiment": ("experiment", "Запустить малый опыт с ответами LLM"),
    "benchmark": ("retrieval_benchmark", "Запустить оценку поиска по конфигурации"),
    "data": ("canonical_memory.__main__", "Данные, валидация и эксперименты памяти"),
    "fetch-membench": ("fetch_membench", "Подготовить данные MemBench из Google Drive или локального ZIP"),
}
SCRIPT_COMMANDS = {
    "compare": ("compare_methods.py", "Сравнить сохранённые результаты поиска"),
    "check-data": ("verify_stage3.py", "Проверить все контролируемые наборы"),
    "check-pilot": ("verify_pilot.py", "Проверить сохранённый запуск с Qdrant и LLM"),
}


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Программный комплекс для оценки внешней памяти LLM")
    descriptions = {**{k: v[1] for k, v in MODULE_COMMANDS.items()}, **{k: v[1] for k, v in SCRIPT_COMMANDS.items()},
                    "test": "Запустить автоматические тесты"}
    parser.add_argument("command", choices=descriptions, help="действие; после команды можно передать --help")
    parser.epilog = "\n".join(f"  {name:12} {description}" for name, description in descriptions.items())
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    arguments = sys.argv[1:]
    if not arguments:
        parser.print_help()
        return
    command = parser.parse_args(arguments[:1]).command
    remaining = arguments[1:]
    sys.argv = [f"run.py {command}", *remaining]
    if command in MODULE_COMMANDS:
        importlib.import_module(MODULE_COMMANDS[command][0]).main()
    elif command in SCRIPT_COMMANDS:
        runpy.run_path(str(ROOT / "scripts" / SCRIPT_COMMANDS[command][0]), run_name="__main__")
    else:
        import unittest
        unittest.main(module=None, argv=["unittest", "discover", "-s", str(ROOT / "tests"), "-v", *remaining])


if __name__ == "__main__":
    main()
