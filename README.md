# 🎙️ Quran Recitation Recognizer

> Upload a recitation and the API tells you which ayah it is.

## Features
- Speech-to-text with `tarteel-ai/whisper-base-ar-quran`
- Arabic normalisation (pyarabic) and fuzzy matching against the full Quran text
- Returns the matching surah and ayah

## Tech
Python · FastAPI · Hugging Face Transformers · PyTorch

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

---
Built by [Ahmed Mostafa](https://github.com/ahmedmostafa147)
