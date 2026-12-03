# MevaAI — Meva va Navlarni Aniqlovchi Intellektual Web Tizim

Ushbu loyiha universitet amaliyoti uchun yaratilgan bo‘lib, foydalanuvchi yuklagan rasm asosida **mevaning turini**, **aniq navini** (masalan, olmaning *Granny Smith, Red Delicious, Golden Delicious, Gala, Fuji, Pink Lady, Honeycrisp, Semerenko* kabi 8 xil navi) va **o‘zbek tilidagi batafsil ma’lumotlarini** chiqarib beradi.

## Loyiha tuzilmasi

- `backend/` — **FastAPI** + **2 bosqichli CLIP AI klassifikator** (`openai/clip-vit-base-patch32`)
  - `backend/data/fruits_catalog.json` — 30 ta meva kategoriyasi va 42 ta nav haqida o‘zbekcha ma’lumotlar bazasi
  - `backend/app/classifier.py` — Meva/meva emasligini ajratuvchi himoya va 2 bosqichli nav klassifikatori
  - `backend/app/main.py` — REST API (`/api/health`, `/api/catalog`, `/api/predict`)
- `frontend/` — **React + Vite + Tailwind CSS** veb interfeysi
- `ml/` — O‘z datasetlaringiz (**VegFru**, **Fruits-360**, **Fruits-262**) bilan `timm` modelini qayta o‘qitish (*fine-tuning*) skriptlari
  - `ml/prepare_dataset.py` — Datasetni `train/val/test` qismlarga ajratish
  - `ml/train.py` — PyTorch (`convnext_tiny`) o‘qitish skripti

## Ishga tushirish

1. **Backend serverni yoqish** (asosiy papkada):
   ```powershell
   uv run uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8010
   ```
2. **Frontend serverni yoqish** (yangi terminalda):
   ```powershell
   cd frontend
   npm.cmd run dev
   ```
3. Brauzerda oching: `http://localhost:5173`

## Dataset bilan modelni o‘qitish (ixtiyoriy)

1. Kaggle/VegFru/Fruits-360 datasetini yuklab oling.
2. Tayyorlash:
   ```powershell
   uv run python ml/prepare_dataset.py --source C:\path\to\raw_fruits
   ```
3. O‘qitish:
   ```powershell
   uv run python ml/train.py --epochs 15 --batch-size 16
   ```
