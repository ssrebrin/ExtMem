# Подготовка данных

Git хранит генератор, схему и небольшой набор примеров из `data/examples/`. Контролируемые наборы генерируются, архив MemBench и корпус УК РФ добавляются локально. Индексы и результаты создаются при запуске команд.

## Контролируемые наборы

```powershell
python run.py data generate
python run.py check-data
```

Генератор создаёт наборы smoke, dev и test с эталонами и пятью форматами импорта в `data/controlled/v1/`. Формат описан в [README набора](controlled/v1/README.md).

## MemBench

```powershell
python -m pip install gdown
python run.py fetch-membench
```

Команда скачивает ZIP по ссылке авторов MemBench, извлекает сценарий FirstAgent / Single-hop и сверяет его SHA‑256. Если в `data/membench/` уже есть архив, команда использует его. Если Google Drive ограничит загрузку, возьмите ZIP по ссылкам в [официальном README MemBench](https://github.com/import-myself/Membench#readme) и запустите `python run.py fetch-membench --archive "путь/к/Membenchdata.zip"`. Настройки запуска описаны в [руководстве по MemBench](../docs/guides/MEMBENCH.md).

## УК РФ

Для воспроизведения исходной оценки возьмите PDF и соответствующие ему вопросы из своей локальной копии:

- `data/criminal_code/Ugolovnyy_kodex_Rossiyskoy_Federatsii.pdf` — PDF корпуса.
- `data/criminal_code/queries.json` — вопросы и эталонные статьи. Этот файл нужен для оценки поиска.

Постройте локальный индекс для поиска:

```powershell
python run.py collect --backend bm25
python run.py search --backend bm25 "хищение"
```

Для оценки используйте `python run.py benchmark --config configs/criminal_code_benchmark.json`. Эта команда строит собственный индекс на время прогона.

Подробности об источниках и версиях данных приведены в [проверке источников](../docs/research/DATASET_AUDIT.md).

## Свои PDF

Документы могут находиться в любой доступной папке. Укажите её через `--pdf-dir` при индексации и поиске. Пример команд приведён в [корневом README](../README.md#поиск-по-папке-pdf).
