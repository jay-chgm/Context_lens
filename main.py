import json
import os
import re
from datetime import datetime
from typing import Generator, Optional

import google.generativeai as genai
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import Column, DateTime, Integer, String, Text, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, declarative_base, sessionmaker


DATABASE_URL = "sqlite:///./contextlens.db"
GEMINI_MODEL_NAME = "gemini-1.5-flash-latest"
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY", "")

DEFAULT_CATEGORY = "General Management"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)
Base = declarative_base()


class WordInsight(Base):
    __tablename__ = "word_insights"

    id = Column(Integer, primary_key=True, index=True)
    word = Column(String(120), nullable=False, index=True)
    sentence = Column(Text, nullable=False, default="")
    translation = Column(Text, nullable=False, default="")
    insight = Column(Text, nullable=False, default="")
    category = Column(String(120), nullable=False, default=DEFAULT_CATEGORY)
    source_url = Column(Text, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


Base.metadata.create_all(bind=engine)


class AnalyzeRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=120)
    sentence: str = Field(default="", max_length=2000)
    source_url: Optional[str] = Field(default=None, max_length=2000)


class AnalyzeResponse(BaseModel):
    translation: str
    insight: str
    category: str
    fallback: bool
    saved: bool
    entry_id: Optional[int] = None
    error: Optional[str] = None


app = FastAPI(title="ContextLens API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def build_default_response(word: str, reason: str = "") -> dict:
    reason_text = reason.strip() if reason else "AI 응답 실패"
    return {
        "translation": f"{word} (기본 번역)",
        "insight": f"자동 분석이 일시적으로 불가하여 기본 설명을 제공합니다. 원인: {reason_text}",
        "category": DEFAULT_CATEGORY,
    }


def sanitize_ai_result(word: str, raw: dict) -> dict:
    translation = str(raw.get("translation", "")).strip()
    insight = str(raw.get("insight", "")).strip()
    category = str(raw.get("category", "")).strip()

    if not translation:
        translation = f"{word} (기본 번역)"
    if not insight:
        insight = "경영학 관점의 설명을 생성하지 못해 기본 응답으로 대체했습니다."
    if not category:
        category = DEFAULT_CATEGORY

    return {
        "translation": translation,
        "insight": insight,
        "category": category,
    }


def extract_json_from_response(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("Empty AI response")

    # 1) ```json ... ``` 같은 마크다운 코드블록 제거
    without_fence = re.sub(
        r"```(?:json)?\s*([\s\S]*?)\s*```",
        r"\1",
        text,
        flags=re.IGNORECASE,
    )
    # 2) 문자열에서 JSON 객체 부분만 정규표현식으로 추출
    match = re.search(r"\{[\s\S]*\}", without_fence)
    if not match:
        raise ValueError("JSON block not found in AI response")

    json_only = match.group(0).strip()
    return json.loads(json_only)


def read_response_text(response: object) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    candidates = getattr(response, "candidates", None) or []
    parts_text = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        parts = getattr(content, "parts", None) or []
        for part in parts:
            value = getattr(part, "text", None)
            if isinstance(value, str) and value.strip():
                parts_text.append(value.strip())

    return "\n".join(parts_text).strip()


def analyze_with_gemini(word: str, sentence: str) -> dict:
    if not GEMINI_API_KEY:
        raise RuntimeError("GOOGLE_API_KEY/GEMINI_API_KEY is not set")

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel(GEMINI_MODEL_NAME)

    prompt = f"""
너는 경영학 학습 코치다.
아래 단어를 문맥 기반으로 해석하고, 경영학 관점의 통찰과 카테고리를 제시해라.

[단어]
{word}

[문장]
{sentence}

규칙:
1) 반드시 JSON 객체 하나만 출력한다.
2) JSON 키는 translation, insight, category 세 개만 사용한다.
3) 모든 값은 한국어로 작성한다.
4) category는 다음 중 하나로 작성한다:
   Finance, Strategy, Marketing, Operations, Leadership, Economics, General Management
"""

    response = model.generate_content(prompt)
    raw_text = read_response_text(response)
    parsed = extract_json_from_response(raw_text)
    return sanitize_ai_result(word, parsed)


@app.get("/health")
def health() -> dict:
    return {"ok": True, "model": GEMINI_MODEL_NAME}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest, db: Session = Depends(get_db)) -> AnalyzeResponse:
    word = payload.word.strip()
    sentence = payload.sentence.strip()
    source_url = (payload.source_url or "").strip() or None

    fallback_used = False
    error_text = ""

    try:
        result = analyze_with_gemini(word=word, sentence=sentence)
    except Exception as exc:
        fallback_used = True
        error_text = f"AI 처리 실패: {exc.__class__.__name__}"
        result = build_default_response(word=word, reason=str(exc))

    saved = False
    entry_id: Optional[int] = None
    try:
        row = WordInsight(
            word=word,
            sentence=sentence,
            translation=result["translation"],
            insight=result["insight"],
            category=result["category"],
            source_url=source_url,
        )
        db.add(row)
        db.commit()
        db.refresh(row)
        saved = True
        entry_id = row.id
    except SQLAlchemyError as exc:
        db.rollback()
        if error_text:
            error_text += " | "
        error_text += f"DB 저장 실패: {exc.__class__.__name__}"

    return AnalyzeResponse(
        translation=result["translation"],
        insight=result["insight"],
        category=result["category"],
        fallback=fallback_used,
        saved=saved,
        entry_id=entry_id,
        error=error_text or None,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
