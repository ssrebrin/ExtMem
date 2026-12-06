"""Prepare the default MemBench scenario from the archive published by its authors."""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from project_paths import DATA_DIR

MEMBENCH_DIR = DATA_DIR / "membench"
ARCHIVE_NAME = "Membenchdata.zip"
SCENARIO = "Categorical data/FirstAgent/Single-hop.json"
SCENARIO_SHA256 = "0e3bc668d5fb4f012ac0f7f07013bd87f14fbd309faeaf33f6798a46a799490a"
DRIVE_FILE_ID = "112Zraj4pTPH4Idph6i1uMOLA_LPFdGr0"


def scenario_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_membench(directory: Path, archive: Path | None = None) -> Path:
    destination = directory / SCENARIO
    if archive is None and destination.is_file() and scenario_hash(destination) == SCENARIO_SHA256:
        return destination

    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".fetch-", dir=directory) as temporary:
        if archive is None:
            archive = directory / ARCHIVE_NAME
            if not archive.is_file():
                archive = Path(temporary) / ARCHIVE_NAME
                subprocess.run(
                    [sys.executable, "-m", "gdown", DRIVE_FILE_ID, "--output", str(archive)],
                    check=True,
                )

        scenario = Path(temporary) / destination.name
        with ZipFile(archive) as source:
            with source.open(f"Membenchdata/{SCENARIO}") as member, scenario.open("wb") as target:
                copyfileobj(member, target)
        if scenario_hash(scenario) != SCENARIO_SHA256:
            raise ValueError("Контрольная сумма сценария MemBench не совпала с эталонной.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        scenario.replace(destination)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description="Скачать и подготовить сценарий MemBench FirstAgent / Single-hop.")
    parser.add_argument("--archive", type=Path, help="Путь к локальному архиву Membenchdata.zip.")
    args = parser.parse_args()
    try:
        destination = prepare_membench(MEMBENCH_DIR, args.archive)
    except subprocess.CalledProcessError:
        parser.error("Загрузка не удалась. Установите gdown или укажите локальный ZIP через --archive.")
    except (OSError, BadZipFile, KeyError, ValueError) as error:
        parser.error(str(error))
    print(destination)
