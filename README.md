# Russian LM Lab

Два воспроизводимых эксперимента: маленький русский GPT с нуля и LoRA-адаптация Qwen.
Можно переключать модели и сравнивать реальные ответы в одном интерфейсе.

[Запустить демо](#запуск) · [Обучение GPT](reports/mini_metrics.json) · [LoRA](reports/lora_metrics.json) · [Ошибки](docs/errors.md)

![Реальная работа интерфейса](docs/demo.gif)

## Что реализовано

Мини-GPT: BPE на train, 3 decoder-блока, размерность 128, 4 attention-head,
RoPE, causal attention, KV-cache, связанные embedding/output веса, 855,680 параметров.
Контекст 128 токенов. Тест сравнивает cached decoding с полным forward и проверяет,
что будущие токены не меняют прошлые. Это учебная модель, она может повторяться и выдавать несвязный текст.

LoRA: `Qwen2.5-0.5B-Instruct`, r=8, alpha=16, dropout=0,05, адаптеры `q_proj`/`v_proj`,
540,672 обучаемых параметров, 80 шагов по 2 примера с gradient accumulation.
Базовые веса заморожены. Loss считается только по ответам, промпт замаскирован.
Лучший checkpoint выбирается по validation response NLL.

## Измеренные результаты

| Мини-GPT: один BPE, одни 4096 test-токенов | NLL | Perplexity |
| - | - | - |
| Частотный unigram | 6.703 | 814.65 |
| GPT со случайными весами | 7.643 | 2086.22 |
| GPT после 2000 шагов | 3.814 | 45.34 |

| Qwen: один токенизатор, одни 32 test-ответа / 2621 токен | Response NLL | Response perplexity |
| - | - | - |
| Исходная Qwen | 2.215 | 9.16 |
| Qwen + LoRA | 2.102 | 8.19 |

Таблицы **нельзя сравнивать между собой**: разные токенизаторы, словари и протоколы.
Снижение teacher-forced loss не доказывает улучшение достоверности или следования инструкциям.
32 ответа – малый pilot, статистическая значимость и устойчивость по нескольким seed не установлены.
Генерация в демо жадная, ограничена по длине. Три реальных проблемных ответа разобраны отдельно.

## Данные и разбиение

Первые 3000 уникальных нормализованных вопросов открытого набора
`Den4ikAI/russian_instructions_2`, фиксированная ревизия. Дубликаты по точному
нормализованному вопросу убираются **до** split; близкие перефразировки не детектируются.
Seed=42, по документам: 2400 train / 300 validation / 300 test.
Mini-GPT обучается на 458,716 train-токенах, BPE строится только по train.
Для быстрой оценки GPT берутся первые 32 непересекающихся окна по 128 токенов validation/test.
LoRA: первые 16 validation и 32 test-документа; промпт обрезается до 96 токенов,
ответ до 95 + EOS. У длинных промптов может теряться часть контекста – это влияет на качество.
Корпус содержит шумные и неверные ответы; размеченный reference не является проверенным фактом.
Списки идентификаторов и источник: [reports/data.json](reports/data.json).

## Запуск

Репозиторий и release приватные. Нужен доступ к GitHub-аккаунту, Python 3.12,
[uv](https://docs.astral.sh/uv/getting-started/installation/) и [GitHub CLI](https://cli.github.com/).
Публичного развёртывания пока нет. GIF выше записан с работающего локального интерфейса.

```bash
gh auth login
gh repo clone SegFaultEnjoyer88005553535/russian-lm-lab
cd russian-lm-lab
uv sync --locked
gh release download v0.1.0 --pattern artifacts.tar.gz
tar -xzf artifacts.tar.gz
shasum -a 256 -c artifacts/SHA256SUMS
uv run python -m russian_lm_lab.demo
```

Открой http://127.0.0.1:7860. Демо содержит три готовых примера и не создаёт публичную ссылку.
На первом запуске Hugging Face скачает закреплённые версии базовых моделей.
Готовые обученные веса, тестовые данные и индексы лежат в приватном release;
в Git хранятся исходники, отчёты и медиа. Запускай команды из корня репозитория.

```bash
uv run uvicorn russian_lm_lab.api:app --host 127.0.0.1 --port 8000
```

API-документация: http://127.0.0.1:8000/docs. `/health` проверяет процесс;
модель загружается лениво при первом запросе. При отсутствии артефактов API отвечает 503.

```bash
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
docker build -t russian-lm-lab .
docker run --rm -p 127.0.0.1:8000:8000 russian-lm-lab
```

Dockerfile требует предварительно распакованные `artifacts/`. В Linux используется CPU PyTorch,
на macOS автоматически выбирается MPS, если он доступен. `uv.lock` фиксирует транзитивные зависимости.
GitHub Actions проверяет стиль, тесты, скачивание release, повторную оценку и сборку контейнера.
Конфигурация: [`.github/workflows/ci.yml`](.github/workflows/ci.yml).
Базовые модели скачиваются из Hugging Face, интернет нужен для первого запуска и обучения.


## Повторить обучение и оценку

```bash
uv run python -m russian_lm_lab.train --steps 2000
uv run python -m russian_lm_lab.lora --steps 80
uv run python -m russian_lm_lab.evaluate
uv run python -m russian_lm_lab.evaluate --with-lora
```

Первая команда скачивает ограниченную выборку корпуса, обучает BPE и GPT;
вторая скачивает Qwen и обучает адаптер. Команды перезаписывают локальные артефакты и отчёты.
Оценка мини-GPT работает с release без скачивания Qwen; `--with-lora` повторяет обе оценки Qwen.
На macOS прогоны выполнены на MPS в float32. GPU в облаке не использовался;
точные побитовые результаты на другом устройстве не гарантируются.
Qwen требует около 2 ГБ под базовые float32 веса и дополнительную память для вычислений.

Пример `POST /generate`: `{"text":"Объясни, что такое база данных.","model":"lora","max_new_tokens":48}`.
Допустимы `mini`, `base`, `lora`; до 1000 символов и 96 новых токенов на запрос.
В ответе `model` и `completion`. Это исследовательское демо для локального использования;
достоверность фактов, качество медицинских советов и пригодность для production не заявляются.

## Лицензии

[Русские инструкции / Den4ikAI](https://huggingface.co/datasets/Den4ikAI/russian_instructions_2)
– MIT согласно карточке набора. [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
– Apache 2.0. Ревизии зафиксированы в исходниках и отчётах.
Код и обученные с нуля веса мини-GPT – MIT; для LoRA сохраняются условия базовой модели.
