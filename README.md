# Проект: Извлечение персонажей (FastAPI)

Принимает текст, находит персонажей (DeepPavlov `ner_rus_bert`), сводит варианты имён,
считает упоминания и строит граф совместной встречаемости. Сайт и Swagger отдаёт сам FastAPI.
Работает локально.

## Структура

```
app/
  main.py          # FastAPI, 4 ошибки, раздача сайта
  schemas.py       # контракт API (Pydantic)
  nlp_service.py   # модель, сведение имён, граф; функция extract_characters(text)
static/index.html  # сайт: таблица, граф, подсветка, «О проекте»
static/examples/   # тексты для кнопок «Пример»
requirements.txt
```

## Запуск (Python 3.10)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m deeppavlov install ner_rus_bert
pip install transformers==4.30.0 protobuf==3.20.0   # только если модель не грузится

uvicorn app.main:app --port 8001

- Сайт: http://127.0.0.1:8001
- Swagger: http://127.0.0.1:8001/docs
- Состояние: http://127.0.0.1:8001/health

### Быстрая проверка сайта без BERT

```powershell
pip install fastapi uvicorn pymorphy3
$env:NLP_MODE="mock"; uvicorn app.main:app --reload
```

`NLP_MODE=broken` всегда отвечает 503

## Контракт

`POST /api/analyze`, тело: `{"text": "..."}` (необязательно `min_mentions`, `max_characters`).

```json
{
  "characters": [
    {"id": "c1", "canonical_name": "Родион Романович Раскольников",
     "mentions": [{"text": "Родя", "start": 102, "end": 106}], "count": 2}
  ],
  "graph": {
    "nodes": [{"id": "c1", "label": "Родион Романович Раскольников", "value": 2}],
    "edges": [{"from": "c1", "to": "c2", "value": 3}]
  },
  "model_used": "DeepPavlov ner_rus_bert", "text_length": 0, "sentence_count": 0, "note": "..."
}
```

`text[start:end]` всегда равно `text` упоминания.

| Код | Когда |
|-----|-------|
| 400 | пустой текст |
| 413 | длиннее `MAX_TEXT_LENGTH` (по умолчанию 15000, меняется переменной окружения) |
| 422 | нет русского текста (мало кириллицы или латиницы больше) |
| 503 | модель не загрузилась или упала |

