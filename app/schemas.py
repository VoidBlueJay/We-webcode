from typing import List, Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    text: str = Field(
        ...,
        description="Художественный текст на русском языке.",
        example="Родион Романович Раскольников вышел на улицу. Родя шёл быстро. Навстречу попалась Соня Мармеладова.",
    )
    min_mentions: int = Field(1, ge=1, description="Скрыть персонажей, упомянутых реже этого числа раз.")
    max_characters: int = Field(60, ge=1, le=500, description="Сколько самых частых персонажей вернуть.")


class Mention(BaseModel):
    text: str = Field(..., description="Фрагмент текста с упоминанием")
    start: int = Field(..., description="Индекс первого символа в исходном тексте")
    end: int = Field(..., description="Индекс символа после последнего (срез text[start:end])")


class Character(BaseModel):
    id: str
    canonical_name: str = Field(..., description="Каноническое имя персонажа")
    mentions: List[Mention]
    count: int


class GraphNode(BaseModel):
    id: str
    label: str
    value: int = Field(..., description="Частотность персонажа")


class GraphEdge(BaseModel):
    source: str = Field(..., alias="from")
    target: str = Field(..., alias="to")
    value: int = Field(..., description="Сколько раз персонажи встретились в одном блоке текста")


class Graph(BaseModel):
    nodes: List[GraphNode]
    edges: List[GraphEdge]


class AnalyzeResponse(BaseModel):
    characters: List[Character]
    graph: Graph
    model_used: str
    text_length: int
    sentence_count: int
    note: Optional[str] = None
