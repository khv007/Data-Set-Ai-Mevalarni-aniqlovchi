from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from transformers import CLIPModel, CLIPProcessor

DEFAULT_MODEL_ID = os.getenv("FRUIT_CLIP_MODEL", "openai/clip-vit-base-patch32")

# Uniform Stage-1 prompt templates prevent descriptive adjective bias across categories.
CATEGORY_NAMES: dict[str, str] = {
    "apple": "apple",
    "pear": "pear",
    "grape": "grapes",
    "orange": "orange citrus",
    "mandarin": "mandarin tangerine",
    "lemon": "yellow lemon",
    "lime": "green lime",
    "grapefruit": "grapefruit",
    "pomegranate": "pomegranate",
    "quince": "quince fruit",
    "persimmon": "persimmon kaki",
    "fig": "fig fruit",
    "peach": "peach",
    "nectarine": "nectarine",
    "apricot": "apricot",
    "plum": "plum",
    "cherry": "cherry",
    "strawberry": "strawberry",
    "raspberry": "raspberry",
    "blueberry": "blueberry",
    "banana": "banana",
    "watermelon": "watermelon",
    "melon": "melon cantaloupe",
    "pineapple": "pineapple",
    "kiwi": "kiwifruit",
    "mango": "mango",
    "avocado": "avocado",
    "coconut": "coconut",
    "papaya": "papaya",
    "dragon_fruit": "dragon fruit pitaya",
}


def build_category_prompts(cat_id: str) -> list[str]:
    name = CATEGORY_NAMES.get(cat_id, cat_id)
    return [
        f"a photo of a {name}, a type of fruit",
        f"a close-up photo of fresh {name}",
        f"a photo of whole or sliced {name}",
    ]

NON_FRUIT_PROMPTS: dict[str, str] = {
    "non_fruit_person": "a photo of a person, human face, or portrait",
    "non_fruit_vehicle": "a photo of a car, truck, vehicle, or street",
    "non_fruit_tech": "a photo of a laptop, smartphone, keyboard, or electronic device",
    "non_fruit_furniture": "a photo of a room, chair, table, or building",
    "non_fruit_document": "a photo of text, a document, chart, or computer screenshot",
    "non_fruit_animal": "a photo of an animal, cat, dog, or bird",
    "non_fruit_vegetable": "a photo of a vegetable such as potato, onion, carrot, cucumber, or cabbage",
    "non_fruit_cooked": "a photo of cooked food, bread, pizza, pasta, or soup",
}


@dataclass
class CatalogData:
    items: list[dict[str, Any]]
    by_id: dict[str, dict[str, Any]]
    by_category: dict[str, list[dict[str, Any]]]
    categories_uz: dict[str, str]


def load_catalog(catalog_path: Path) -> CatalogData:
    with catalog_path.open("r", encoding="utf-8") as f:
        items: list[dict[str, Any]] = json.load(f)

    by_id: dict[str, dict[str, Any]] = {}
    by_category: dict[str, list[dict[str, Any]]] = {}
    categories_uz: dict[str, str] = {}

    for item in items:
        by_id[item["id"]] = item
        cat_id = item["category_id"]
        by_category.setdefault(cat_id, []).append(item)
        categories_uz[cat_id] = item["category_uz"]

    return CatalogData(
        items=items,
        by_id=by_id,
        by_category=by_category,
        categories_uz=categories_uz,
    )


class FruitClassifier:
    """Two-stage hierarchical CLIP classifier with non-fruit guard and optional fine-tuned checkpoint."""

    def __init__(self, catalog_path: Path, model_id: str = DEFAULT_MODEL_ID) -> None:
        self.catalog = load_catalog(catalog_path)
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.processor = CLIPProcessor.from_pretrained(self.model_id)
        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device)
        self.model.eval()

        self._stage1_keys: list[str] = []
        self._stage1_is_fruit: list[bool] = []
        self._stage1_embeddings: torch.Tensor
        self._variety_embeddings: dict[str, torch.Tensor] = {}

        self._build_prompt_embeddings()

    @torch.inference_mode()
    def _encode_prompts(self, prompts: list[str]) -> torch.Tensor:
        inputs = self.processor(text=prompts, return_tensors="pt", padding=True, truncation=True).to(self.device)
        features = self.model.get_text_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        return F.normalize(features, dim=-1)

    def _build_prompt_embeddings(self) -> None:
        stage1_vecs: list[torch.Tensor] = []

        # Encode balanced category prototypes
        for cat_id in self.catalog.by_category.keys():
            prompts = build_category_prompts(cat_id)
            feats = self._encode_prompts(prompts)
            mean_vec = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
            stage1_vecs.append(mean_vec.squeeze(0))
            self._stage1_keys.append(cat_id)
            self._stage1_is_fruit.append(True)

        # Encode non-fruit distractors
        non_fruit_items = list(NON_FRUIT_PROMPTS.items())
        nf_feats = self._encode_prompts([p for _, p in non_fruit_items])
        for idx, (nf_key, _) in enumerate(non_fruit_items):
            stage1_vecs.append(nf_feats[idx])
            self._stage1_keys.append(nf_key)
            self._stage1_is_fruit.append(False)

        self._stage1_embeddings = torch.stack(stage1_vecs, dim=0)

        # Encode fine-grained variety prototypes (prompt ensemble per variety)
        for item in self.catalog.items:
            prompts = item.get("visual_prompts") or [f"a photo of {item['variety_uz']}"]
            feats = self._encode_prompts(prompts)
            mean_vec = F.normalize(feats.mean(dim=0, keepdim=True), dim=-1)
            self._variety_embeddings[item["id"]] = mean_vec.squeeze(0)

    @torch.inference_mode()
    def predict(self, image: Image.Image, top_k: int = 3) -> dict[str, Any]:
        started = time.perf_counter()

        # Respect EXIF orientation (important for mobile photos!) and ensure RGB
        clean_img = ImageOps.exif_transpose(image).convert("RGB")
        inputs = self.processor(images=clean_img, return_tensors="pt").to(self.device)
        img_features = self.model.get_image_features(**inputs)
        if not isinstance(img_features, torch.Tensor):
            img_features = img_features.pooler_output
        img_features = F.normalize(img_features, dim=-1).squeeze(0)

        logit_scale = self.model.logit_scale.exp().clamp(max=100.0)

        # Stage 1: Fruit category vs non-fruit gate
        s1_logits = logit_scale * (img_features @ self._stage1_embeddings.T)
        s1_probs = F.softmax(s1_logits, dim=-1)

        best_idx = int(torch.argmax(s1_probs).item())
        best_key = self._stage1_keys[best_idx]
        best_is_fruit = self._stage1_is_fruit[best_idx]
        best_cat_prob = float(s1_probs[best_idx].item())

        fruit_mask = torch.tensor(self._stage1_is_fruit, device=self.device, dtype=torch.bool)
        total_fruit_prob = float(s1_probs[fruit_mask].sum().item())

        if not best_is_fruit or total_fruit_prob < 0.38 or best_cat_prob < 0.14:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
            return {
                "is_fruit": False,
                "message": "Rasmda aniq meva topilmadi. Iltimos, mevani yaqinroq va yorug‘roq fonda suratga olib qayta yuklang.",
                "confidence": round(best_cat_prob * 100, 1),
                "fruit_probability": round(total_fruit_prob * 100, 1),
                "detected_non_fruit": None if best_is_fruit else best_key,
                "category": None,
                "top_prediction": None,
                "top_k": [],
                "inference_ms": elapsed_ms,
            }

        # Top fruit categories from Stage 1 (for context if user wants alternatives)
        cat_scores: list[tuple[str, float]] = []
        for idx, is_f in enumerate(self._stage1_is_fruit):
            if is_f:
                cat_scores.append((self._stage1_keys[idx], float(s1_probs[idx].item())))
        cat_scores.sort(key=lambda x: x[1], reverse=True)

        top_cat_id, top_cat_prob = cat_scores[0]
        cat_varieties = self.catalog.by_category[top_cat_id]

        # Stage 2: Fine-grained variety ranking within the detected fruit category
        if len(cat_varieties) == 1:
            primary_item = cat_varieties[0]
            ranked_items: list[tuple[dict[str, Any], float]] = [(primary_item, top_cat_prob)]
            # Fill remaining Top-K slots from runner-up fruit categories
            for alt_cat_id, alt_prob in cat_scores[1:]:
                if len(ranked_items) >= top_k:
                    break
                alt_varieties = self.catalog.by_category[alt_cat_id]
                if len(alt_varieties) == 1:
                    ranked_items.append((alt_varieties[0], alt_prob))
                else:
                    # Pick best matching variety from that alternative category
                    alt_vecs = torch.stack([self._variety_embeddings[v["id"]] for v in alt_varieties], dim=0)
                    alt_logits = logit_scale * (img_features @ alt_vecs.T)
                    best_alt_v = int(torch.argmax(alt_logits).item())
                    ranked_items.append((alt_varieties[best_alt_v], alt_prob))
        else:
            var_vecs = torch.stack([self._variety_embeddings[v["id"]] for v in cat_varieties], dim=0)
            # Slightly sharper temperature for fine-grained cultivar discrimination
            var_logits = (logit_scale * 1.15) * (img_features @ var_vecs.T)
            var_probs = F.softmax(var_logits, dim=-1)

            sorted_indices = torch.argsort(var_probs, descending=True).tolist()
            ranked_items = [
                (cat_varieties[idx], float(var_probs[idx].item()))
                for idx in sorted_indices[:top_k]
            ]

        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

        def serialize_prediction(item: dict[str, Any], score: float) -> dict[str, Any]:
            return {
                "id": item["id"],
                "category_id": item["category_id"],
                "category_uz": item["category_uz"],
                "variety_uz": item["variety_uz"],
                "latin_name": item["latin_name"],
                "origin": item["origin"],
                "taste": item["taste"],
                "season": item["season"],
                "calories_per_100g": item["calories_per_100g"],
                "vitamins": item["vitamins"],
                "benefits_uz": item["benefits_uz"],
                "description_uz": item["description_uz"],
                "emoji": item["emoji"],
                "accent_color": item["accent_color"],
                "confidence": round(score * 100, 1),
            }

        serialized_top_k = [serialize_prediction(item, prob) for item, prob in ranked_items]

        return {
            "is_fruit": True,
            "message": "Meva muvaffaqiyatli aniqlandi",
            "category": {
                "id": top_cat_id,
                "name_uz": self.catalog.categories_uz[top_cat_id],
                "confidence": round(top_cat_prob * 100, 1),
                "has_multiple_varieties": len(cat_varieties) > 1,
                "total_varieties_in_category": len(cat_varieties),
            },
            "top_prediction": serialized_top_k[0],
            "top_k": serialized_top_k,
            "inference_ms": elapsed_ms,
        }
