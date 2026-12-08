import os
import re
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, PlainTextResponse

from app.nlp_service import ModelUnavailableError, get_extractor
from app.schemas import AnalyzeRequest, AnalyzeResponse

MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "15000"))
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
EXAMPLES = {"lovecraft": "lovecraft.txt", "vonnegut": "vonnegut.txt"}
CYRILLIC = re.compile(r"[А-Яа-яЁё]")
LATIN = re.compile(r"[A-Za-z]")

app = FastAPI(
    title="Проект: Извлечение персонажей",
    description=(
        "Находит персонажей в художественном тексте, сводит разные имена одного героя "
        "(Раскольников, Родион, Родя), считает упоминания и строит граф совместной встречаемости."
    ),
    version="1",
    docs_url=None,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def load_model() -> None:
    get_extractor()


@app.get("/docs", include_in_schema=False)
def swagger_docs():
    page = get_swagger_ui_html(openapi_url=app.openapi_url, title=app.title)
    style = "<style>.swagger-ui .info .title small{display:none}</style></head>"
    return HTMLResponse(page.body.decode("utf-8").replace("</head>", style, 1))


@app.get("/", include_in_schema=False)
def index():
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/examples/{name}", include_in_schema=False)
def example(name: str):
    filename = EXAMPLES.get(name)
    if filename is None:
        raise HTTPException(status_code=404, detail="Пример не найден.")
    return PlainTextResponse((STATIC_DIR / "examples" / filename).read_text(encoding="utf-8"))


@app.get("/health", tags=["System"], summary="Состояние сервиса")
def health():
    ex = get_extractor()
    return {
        "status": "ok" if ex.ready else "degraded",
        "mode": ex.mode,
        "model_loaded": ex.ready,
        "max_text_length": MAX_TEXT_LENGTH,
        "error": ex.load_error,
    }


@app.post(
    "/api/analyze",
    response_model=AnalyzeResponse,
    tags=["NLP"],
    summary="Найти персонажей и построить граф",
    responses={
        400: {"description": "Пустой текст"},
        413: {"description": "Текст длиннее лимита"},
        422: {"description": "Неподдерживаемый язык (нужна кириллица) или неверный формат запроса"},
        503: {"description": "NLP-модель недоступна"},
    },
)
def analyze(payload: AnalyzeRequest):
    text = payload.text

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="Текст пустой. Пустота анализу не поддается.")

    if len(text) > MAX_TEXT_LENGTH:
        raise HTTPException(
            status_code=413,
            detail=f"Текст слишком длинный: {len(text)} символов, максимум {MAX_TEXT_LENGTH}.",
        )

    cyr, lat = len(CYRILLIC.findall(text)), len(LATIN.findall(text))
    if cyr < 3 or lat > cyr:
        raise HTTPException(status_code=422, detail="Неподдерживаемый язык: у нас здесь русская молва.")

    try:
        return get_extractor().analyze(
            text, min_mentions=payload.min_mentions, max_characters=payload.max_characters
        )
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
