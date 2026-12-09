# SciDat · экспериментальная среда

SciDat измеряет, как изменения пары промптов влияют на русские и английские научные тексты. Модель готовит конспект и профиль исходника, затем пишет статью. Все вычисления живой итерации выполняются на сервере. Локальная машина готовит нормализованную выборку, версионирует код и промпты, получает архив и анализирует результаты.

## Запуск на сервере

Разверните зафиксированный коммит ветки `environment-preparation` в `~/scidat-expenv`. Код и конфигурации поставляются через GitHub. Отдельно загрузите входной ZIP и настройте `LLM_API_KEY` в окружении либо в игнорируемом файле `.env` в корне проекта. Для приёмки используйте готовый пакет из двух русских и двух английских текстов. [Порядок развёртывания и проверки 2+2](docs/server-pilot.md) · [Ресурсы JupyterHub](docs/jupyterhub-resources.md)

```bash
bash setup-server.sh
.venv/bin/python -m zipfile -e exports/acceptance-2ru-2en-v1.zip datasets
.venv/bin/python run.py start --dataset datasets/acceptance-2ru-2en-v1 --run acceptance-001
.venv/bin/python run.py status --run acceptance-001
```

После установки для каждой следующей итерации достаточно `run.py start` с её пакетом и новым ID. Команда отделяет рабочий процесс от терминала. `status` и `runs/<ID>/progress.log` показывают стадию, счётчики и причину остановки. После остановки процесса повторите команду с теми же условиями. Готовые ответы и измерения проверяются перед повторным использованием. Изменение кода, промпта или входа требует нового ID. Вся очередь конспектов, статей и повторов имеет один предел — 20 одновременных запросов.

## Эксперимент и результаты

Для независимого расчёта пяти метрик на 18 корпусах Gritsai и двух классификационных поднаборах LLMTrace предусмотрена отдельная точка входа `python -m research_reproduction`. [Подготовка данных, команды и проверка воспроизведения](research_reproduction/README.md)

- Точная архивная пара V2 находится в `prompts/pair.json`. Базовый профиль лаборатории — максимальное рассуждение и общий лимит ответа статьи 32 768 токенов. Конспект отправляется без явного числового лимита. Любое завершение `length` исключает пару с сохранением ответа. Для длины статьи отчёт сохраняет исходную и полученную длину.
- SaT `sat-12l-sm` делит исходные строки RU/EN на предложения. Далее RoBERTa кодирует весь документ контекстными блоками. Оконные оценки используют авторский оцениватель PHD, ширину **100 субтокенов и шаг 32** с последним окном на конце документа. Глобальная PHD использует все токены и отдельную схему оценивания. E5 измеряет сдвиги после лексических замен и перестановок. [Формулы и параметры](docs/metrics.md) · [Ресурсы сегментатора](transforms/INSTALL.md)
- После проверки пригодности обеих сторон пары языки выравниваются до меньшего количества. Отчёт показывает состав, исключения, KLTTS, обе KL и их сумму, JSD, KLshuffle и дополнительные статистики. Единица для гистограмм TTS — одно среднее по статье. При сравнении промптов учитываются общие исходники и одинаковые границы корзин.
- Профилирование включено по умолчанию. В JSONL и JSON/CSV сохраняются времена стадий и вложенных операций, контрольные точки, ожидание запросов и доступные измерения памяти. Для технического сравнения задайте `SCIDAT_PROFILE=0` отдельному запуску.
- Настройки разделены между `generation/defaults.json`, `measurement/defaults.json`, `transforms/defaults.json` и `pipeline/analysis-defaults.json`. Переопределения передаются как `--config experiment.json` с одноимёнными секциями `generation`, `measurement`, `transforms` и `analysis`.

| Внутри `runs/<ID>/result/` | Назначение |
|---|---|
| `conditions.json`, `implementation/`, `input/` | Эффективные настройки, Git-ревизия и точные файлы реализации, входной манифест, тексты и хеши |
| `generation/`, `cohort.json`, `corpus/` | Шаблоны, отправленные сообщения, ответы, завершения, usage, очереди, итог по каждому исходнику и тексты генераций |
| `transformations/`, `measurement-checkpoints/`, `measurements.json` | Границы, перестановки, замены, научные параметры, покрытие, документные и оконные измерения |
| `tables/` | Членство пар, документы, окна, корзины, вероятности и сводки ALL/RU/EN в JSON и CSV |
| `profiling/`, `execution.json` | Сессии, профиль и времена этапов. Время до проверенного ZIP — во внешней квитанции |
| `report.html` и пять файлов SVG | Графики TTS, глобальной PHD, MLE, семантических сдвигов и длин статей. Все рисунки встроены в HTML и доступны отдельно. Подписи ведут к сохранённым данным. |
| `target-comparison.json`, `target-comparison.csv` | Три цели протокола для ALL, фактические значения, отклонения от целей и статус каждой оценки. |

## Импорт и повторный анализ

После завершения скачайте оба файла из `exports/` — `<ID>.zip` и `<ID>.receipt.json`. На локальной машине `python run.py import exports/acceptance-001.zip --workspace ../scidat-preparation` помещает приёмочный прогон в область доводки. Для научной итерации `python run.py import exports/iter001.zip` публикует проверенный результат в локальную `runs/iter001/result/`. Каждый следующий вариант сохраняет связь с родителем и точными текстами.

Чтобы открыть завершённый или импортированный запуск в актуальном оформлении, укажите его ID при сборке отчёта. Команда ниже использует ID первого базового эксперимента.

```console
python run.py report --run iter001-baseline-v1
```

Откройте `runs/iter001-baseline-v1/report/report.html`. Команда сверяет файлы с манифестом и собирает отчёт из сохранённых JSON/CSV. Исходный отчёт запуска хранится в соседнем `result/`. Для перехода по ссылкам на таблицы и профиль времени сохраните эту структуру каталогов.

```console
python run.py remeasure --parent iter001 --run iter001-window16 --config window16.json
python run.py reaggregate --parent iter001 --run iter001-bins6 --config bins6.json
python run.py compare --left iter001 --right iter002 --output exports/compare-001-002
```

Для первого примера `window16.json` содержит `{"measurement":{"tts_stride":16}}`. Для второго `bins6.json` содержит `{"analysis":{"bins":6}}`. Повторные измерения используют замороженный корпус. Агрегация и сравнение работают по сохранённым данным и не требуют сервиса генерации. Для всех команд `--workspace` указывает область хранения запусков и архивов.

## Локальные данные и проверки

Пул скрининга 2.10.0 хранит 22 856 файлов (17 740 RU, 5 116 EN, 21 450 групп дублей). Каталог `local_pool/catalog.csv` содержит метаданные и SHA-256. `selection/` и `preprocessing/` работают с локальным пулом. Входной пакет и результаты поставляются отдельно от Git. Для выпуска нового сбалансированного пакета используйте положительное чётное число исходников.

```console
python -B -m selection.pool
python -B -m selection.release --count 200 --output datasets/pilot200
python -m zipfile -c exports/pilot200.zip datasets/pilot200
python -B -m unittest generation.test_runner measurement.test_engine pipeline.test_analysis transforms.test_transforms
python -B -m unittest discover -s tests -v
```

Технические тесты выполняются с подменой генератора и моделей на Python 3.11+ с NumPy, SciPy, Matplotlib и psutil. Локальный тест `python -B -m unittest selection.test_release` проверяет выпуск пакета. Настоящий GPU-инференс, сеть лаборатории и длительность научной итерации проверяются на целевом сервере.

## Финальный профиль V2

Для установки и пилота используйте [порядок приёмки 2+2](docs/server-pilot.md). Конфигурация [final.json](profiles/final.json) явно требует CUDA и задаёт все научные параметры при повторном измерении старого архива. Проверка [исторического профиля](profiles/historical-v2.json) требует также `.venv/bin/python -m transforms.provision --model sat-3l-sm --download`.

```bash
.venv/bin/python -m generation.verify_v2 runs/iter002-science400-v2/result
.venv/bin/python run.py remeasure --parent iter002-science400-v2 --run v2-frozen-final-001 --config profiles/final.json
.venv/bin/python run.py compare-methods --left iter002-science400-v2 --right v2-frozen-final-001 --output exports/v2-method-control-001
.venv/bin/python run.py start --dataset datasets/science400-v1 --run v2-repeat-final-001 --config profiles/final.json
.venv/bin/python run.py status --run v2-repeat-final-001
```

Эти ID обозначают отдельные запуски владельца после заморозки ориентиров. Чтобы применить проверенный файл порогов, укажите в копии финального конфига `analysis.targets` с путём относительно конфига. SciDat проверит и включит содержимое в условия запуска. Калибровочный файл дозы задаёт `transforms.dose_calibration`. Пустое значение сохраняет причину недоступности контроля. Выпуск сегментов и его независимая проверка описаны в [протоколе сегментов](docs/segments.md). Облачный бенчмарк и калибровка ориентиров описаны в [руководстве по открытым корпусам](research_reproduction/README.md).
