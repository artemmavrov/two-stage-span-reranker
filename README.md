# price_from_dialogue

## Инструкция по запуску

### 1. Требования и установка окружения

Проект использует [uv](https://docs.astral.sh/uv/) и Python 3.12. Все команды выполняются из директории `price_from_dialogue/`.

```bash
cd price_from_dialogue
uv sync
```

Исходные CSV-файлы (`train.csv`, `val.csv`, `test.csv`) ожидаются в `../data/` (путь можно переопределить флагом `--input`).

---

### 2. Доступные модели

Конфигурация профилей и артефактов описана в `configs/models.yaml`. Посмотреть список профилей:

```bash
uv run infer --list-models
```

| Профиль (`--model`) | Описание | Требования к железу |
|---|---|---|
| `qwen-reranker` *(по умолчанию)* | Основная модель: `RuModernBERT` (Banded Biaffine Top-5) + `Qwen/Qwen3.5-4B` (LoRA) | GPU ≥ 12 ГБ VRAM (или ≥ 8 ГБ с `--load-in-4bit`) |
| `ensemble-champion` | Ансамбль из 3 веток: `Qwen/Qwen3.5-4B` (Biaffine + Span) + `t-tech/T-lite-it-2.1` 8B (QLoRA, Biaffine) | GPU ≥ 16 ГБ VRAM |
| `encoder-fast` | Лёгкий одиночный энкодер `RuModernBERT` без LLM | CPU или любой GPU |

---

### 3. Скачивание обученных весов

Веса и LoRA-адаптеры скачиваются с Hugging Face в локальную директорию `models/` (поддерживается выборочная загрузка под нужный профиль):

```bash
# Веса для основной модели (по умолчанию: qwen-reranker)
uv run download-models --model qwen-reranker

# Веса для ансамбля-чемпиона
uv run download-models --model ensemble-champion

# Веса для быстрого энкодера
uv run download-models --model encoder-fast

# Или сразу все артефакты
uv run download-models --model all
```

---

### 4. Инференс и генерация `answer.csv`

```bash
# Основная модель (qwen-reranker)
uv run infer --model qwen-reranker --input ../data/test.csv --output answer.csv

# Ансамбль-чемпион (максимальное качество)
uv run infer --model ensemble-champion --input ../data/test.csv --output answer.csv

# Быстрый энкодер без LLM (работает в том числе на CPU)
uv run infer --model encoder-fast --input ../data/test.csv --output answer.csv
```

Полезные опции `uv run infer`:
- `--auto-download` — автоматически докачать отсутствующие веса перед запуском;
- `--load-in-4bit` — принудительно включить 4-bit NF4 квантизацию для всех LLM-веток (экономит VRAM на GPU 12–16 ГБ);
- `--limit N` — быстрый smoke-прогон на первых `N` диалогах;
- `--no-mlflow` — отключить логирование запуска в MLflow;
- переменная окружения `PRICE_MODEL_PROFILE` (или `.env`, см. `.env.example`) задаёт профиль по умолчанию без передачи `--model`.

Скрипт автоматически валидирует формат `answer.csv` (кодировка UTF-8, заголовок `chat_id,target_price`, совпадение всех `chat_id`, отсутствие пустых значений).

---

### 5. Локальная оценка качества (`val.csv`) и MLflow

```bash
# Оценка на валидации с расчётом Macro-F1 и F1 по каждой вертикали + записью в MLflow
uv run infer --model qwen-reranker --input ../data/val.csv --output val_answer.csv --evaluate

# Запуск локального MLflow UI (http://127.0.0.1:5000)
uv run mlflow-ui
```

---

### 6. Воспроизведение обучения и проверки кода

```bash
# Stage 1: обучение энкодера Banded Biaffine Top-5 и 5-fold OOF для обучения реранкера
uv run python -m price_from_dialogue.train --config configs/ablation2_top5_biaffine_rumodernbert.yaml
uv run python -m price_from_dialogue.oof --config configs/oof_ablation2_top5_biaffine_ep3.yaml

# Stage 1 (альтернативный энкодер для ансамбля / encoder-fast)
uv run python -m price_from_dialogue.train --config configs/ablation2_rumodernbert_services_weight.yaml
uv run python -m price_from_dialogue.oof --config configs/oof_ablation2_rumodernbert.yaml

# Stage 2: обучение LLM-реранкеров (LoRA / QLoRA)
uv run python -m price_from_dialogue.llm.reranker --config configs/llm_exp2_reranker_lora.yaml
uv run python -m price_from_dialogue.llm.reranker --config configs/llm_final_tlite21_8b_reranker_qlora_ep5.yaml

# Юнит-тесты и линтер
uv run pytest
uv run ruff check .
```
