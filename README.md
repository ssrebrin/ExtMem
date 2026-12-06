# Внешняя память больших языковых моделей

Программный комплекс для сравнительной оценки лексической, векторной, графовой, иерархической и структурированной памяти LLM.

## Навигация

| Что нужно | Где найти |
|---|---|
| Модели, сценарии, метрики и правила сравнения | [Протокол экспериментов](docs/EXPERIMENT_PROTOCOL.md) |
| Датасеты, лицензии и ограничения | [Проверка источников](docs/research/DATASET_AUDIT.md) |
| Подготовка данных и форматы импорта | [Данные проекта](data/README.md) |
| Как подключить память или LLM | [Контракт памяти и конфигурация эксперимента](docs/development/MEMORY_CONTRACT.md) |

## Структура проекта

```text
ExtMem/
├── run.py                  Единая точка запуска
├── src/                    Код стенда и подготовки данных
│   ├── canonical_memory/    Канонические данные, метрики и пилот
│   ├── retrieval_datasets/  Загрузчики УК РФ, MemBench и папок PDF
│   ├── database.py          Адаптеры Qdrant и SQLite/BM25
│   ├── retrieval_benchmark.py Индексация, поиск, оценка и отчёты
│   └── project_paths.py     Общие пути проекта
├── configs/                Параметры экспериментов
├── data/                   Данные, вопросы и сохранённые индексы
│   ├── controlled/v1/      Smoke, dev и три test-корпуса
│   ├── criminal_code/      PDF УК РФ и вопросы
│   ├── examples/           Небольшой набор фактов и вопросов
│   ├── indexes/            SQLite-индекс BM25
│   └── membench/           Исходные файлы MemBench
├── results/                Локальные результаты запусков и проверок
├── docs/                   Протокол и руководства по настройке
├── scripts/                Проверки и обработка результатов
├── tests/                  Автоматические тесты
└── docker/                 Файл образа Qdrant
```

## Начать работу

Для воспроизведения экспериментов используйте Python 3.12. Из корня проекта установите зависимости и сгенерируйте контролируемые наборы:

```powershell
python -m pip install -r requirements-research.txt -c configs/stage4-constraints.txt
python run.py data generate
```

Посмотреть команды и проверить проект без запуска генеративной модели:

```powershell
python run.py --help
python run.py test
python run.py check-data
```

Для полного пробного запуска подготовьте Qdrant по инструкции ниже, запустите Ollama с закреплённой Llama и загрузите снимок E5 в локальный кеш. Версии и команда скачивания E5 указаны в [руководстве по окружению](docs/development/MEMORY_CONTRACT.md#окружение-и-запуск).

```powershell
python run.py data pilot --with-llm --vector-engine qdrant
python run.py check-pilot
```

Проверить отдельный набор:

```powershell
python run.py data validate data/controlled/v1/smoke/dataset.json
```

Настройки по умолчанию находятся в `configs/`; автоматического скачивания моделей при пилоте нет. Команды с относительными входными путями запускаются из корня проекта. Сам `run.py` можно вызвать по полному пути из другой папки: стандартные пути данных и результатов определяются по расположению проекта.

## Запустить Qdrant в Docker

Запустите Docker Desktop в режиме Linux-контейнеров. Движок готов, когда `docker version` выводит раздел `Server`. Для первого запуска выполните из корня проекта:

```powershell
docker build -t extmem-qdrant:1.19.2 ./docker
docker run -d --name extmem-qdrant -p 127.0.0.1:6333:6333 --mount "type=volume,source=extmem_qdrant_data,target=/qdrant/storage" extmem-qdrant:1.19.2
```

При следующем запуске используйте `docker start extmem-qdrant`. Проверить готовность сервера можно командой `Invoke-WebRequest -UseBasicParsing http://127.0.0.1:6333/readyz`. Коллекции хранятся в томе `extmem_qdrant_data`, HTTP API доступен на `127.0.0.1:6333`. Python и Ollama запускаются отдельно. Для команд с `--backend bm25` достаточно Python.

## Настроить оценку поиска

Подготовьте входные данные выбранного сценария. Для MemBench выполните скачивание или укажите локальный ZIP. Для УК РФ положите PDF и вопросы по путям из [инструкции по данным](data/README.md).

```powershell
python -m pip install gdown
python run.py fetch-membench
```

```powershell
python run.py benchmark                                     # MemBench и Qdrant
python run.py benchmark --config configs/criminal_code_benchmark.json # УК РФ и BM25
```

Чтобы прогнать тот же корпус на другом хранилище, скопируйте его конфиг и поменяйте `backend` на `bm25` или `qdrant`. Qdrant по умолчанию подключается к локальному контейнеру. Для другого адреса укажите `db_url`. В benchmark BM25 по умолчанию использует SQLite в памяти. Относительные пути к данным и результатам отсчитываются от каталога конфига.

Для векторного поиска укажите `embedding_model` и префиксы `document_prefix` и `query_prefix`, которые ожидает модель. Если модель работает с исходным текстом, задайте пустые префиксы. Каждый прогон строит собственный индекс. Конфиг, метаданные и CSV-отчёты сохраняются в `results_dir`. Модель генерации ответов задаётся отдельно, например через `python run.py experiment --model llama3.1:8b`.

- **Новый датасет.** Добавьте загрузчик `load(config)` в [src/retrieval_datasets/](src/retrieval_datasets/). Он возвращает [`RetrievalDataset`](src/retrieval_datasets/contracts.py) с документами, запросами и отображением ID запросов в эталонные ID. Для поиска внутри диалога задайте одинаковый `scope_id` у запроса и доступных ему документов. Зарегистрируйте загрузчик в [`DATASET_LOADERS`](src/retrieval_datasets/__init__.py) и задайте его имя в поле `dataset` конфига.
- **Новое хранилище.** Реализуйте [`DatabaseAdapter`](src/database.py) и зарегистрируйте фабрику через `register_database_adapter`. Для прогона задайте её имя в `backend` и передайте подключение в `db_url`. Метод `search` фильтрует кандидатов по `scope_id`, если он задан. Метод `delete_dataset` удаляет индекс текущего прогона.

## Запустить эксперимент с изменениями памяти

```powershell
python run.py data experiment --config configs/experiment_stage4.json
```

Этот конфиг запускает все пять методов на восьми диагностических вопросах dev с генерацией Llama. Добавьте `--retrieval-only`, чтобы измерить только поиск. Для двух прежних реализаций можно использовать `configs/experiment_dev.json`. Установка, параметры методов и создание графиков по сохранённым запускам описаны в [руководстве по эксперименту](docs/development/MEMORY_CONTRACT.md).

## Поиск по папке PDF

Укажите путь к своей папке с документами при индексации и поиске. Комплекс обработает PDF с текстовым слоем, включая файлы в подпапках, и покажет найденные фрагменты с именем файла и номером страницы.

```powershell
$pdfDir = "C:\Documents\PDF"
python run.py collect --pdf-dir $pdfDir --backend bm25
python run.py search "поисковый запрос" --pdf-dir $pdfDir --backend bm25
```

Повторите `collect` после изменения состава папки. Для индексации нужен хотя бы один PDF с извлекаемым текстом. Для сканов сначала выполните распознавание текста (OCR). Для векторного поиска запустите Qdrant и укажите `--backend qdrant` в обеих командах.

## Команды

| Команда | Назначение |
|---|---|
| `python run.py collect` | Индексация статей УК РФ или папки PDF с `--pdf-dir` |
| `python run.py search` | Поиск статей или фрагментов PDF с `--pdf-dir` |
| `python run.py evaluate` | Оценка поиска по УК РФ |
| `python run.py experiment` | Малый опыт No Memory / BM25 / Vector / Oracle |
| `python run.py benchmark` | Оценка поиска по конфигу. По умолчанию MemBench и Qdrant |
| `python run.py fetch-membench` | Подготовка сценария MemBench из Google Drive или локального ZIP |
| `python run.py compare` | Сравнение сохранённых результатов УК РФ |
| `python run.py data` | Генерация, проверка, окружение и пилот |
| `python run.py data experiment` | Единый сценарий памяти и LLM по конфигу |
| `python run.py data report` | Сводные таблицы и графики по одному или нескольким сохранённым запускам |
| `python run.py test` | Автоматические тесты |
| `python run.py check-data` | Проверка пяти канонических наборов |
| `python run.py check-pilot` | Проверка сохранённого полного пилота |

После любой команды можно добавить `--help`.
