from __future__ import annotations

import io
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from app.classifier import FruitClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
CATALOG_PATH = BASE_DIR / "data" / "fruits_catalog.json"

MAX_FILE_BYTES = 15 * 1024 * 1024  # 15 MB

classifier: FruitClassifier | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global classifier
    classifier = FruitClassifier(catalog_path=CATALOG_PATH)
    yield
    classifier = None


app = FastAPI(
    title="MevaAI — Meva va Navlarni Aniqlash API",
    description="Mevalar va ularning navlarini rasm orqali aniqlovchi intellektual FastAPI xizmati",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    if classifier is None:
        return {"status": "loading"}
    return {
        "service": "meva-ai",
        "status": "ready",
        "model_id": classifier.model_id,
        "device": classifier.device,
        "total_categories": len(classifier.catalog.by_category),
        "total_varieties": len(classifier.catalog.items),
    }


@app.get("/api/catalog")
def get_catalog(category: str | None = None, q: str | None = None) -> dict:
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model hali yuklanmoqda")

    items = classifier.catalog.items
    if category:
        items = [it for it in items if it["category_id"] == category]
    if q:
        needle = q.strip().lower()
        items = [
            it
            for it in items
            if needle in it["variety_uz"].lower()
            or needle in it["category_uz"].lower()
            or needle in it["latin_name"].lower()
            or needle in it["description_uz"].lower()
        ]

    categories = [
        {
            "id": cat_id,
            "name_uz": name_uz,
            "count": len(classifier.catalog.by_category[cat_id]),
        }
        for cat_id, name_uz in classifier.catalog.categories_uz.items()
    ]

    cleaned_items = [
        {k: v for k, v in it.items() if k != "visual_prompts"}
        for it in items
    ]

    return {
        "categories": categories,
        "items": cleaned_items,
        "total": len(cleaned_items),
    }


@app.post("/api/predict")
async def predict_fruit(file: UploadFile = File(...)) -> dict:
    if classifier is None:
        raise HTTPException(status_code=503, detail="Model hali yuklanmoqda, biroz kuting")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Bo‘sh fayl yuborildi")
    if len(content) > MAX_FILE_BYTES:
        raise HTTPException(status_code=413, detail="Rasm hajmi 15 MB dan oshmasligi kerak")

    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Yuklangan fayl haqiqiy rasm formatida emas") from exc

    return classifier.predict(image, top_k=3)


FRONTEND_DIST = BASE_DIR.parent / "frontend" / "dist"
if FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
