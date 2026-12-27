# 🎙️ Quran Recitation Checker

> Upload a recitation and its surah number; the API finds the matching ayah and how close the recitation is.

## What it does
- Speech-to-text with the open model `tarteel-ai/whisper-base-ar-quran`
- Removes diacritics, then fuzzy-matches against every ayah in that surah
- Returns the ayah number, the correct text and a similarity score (matches need 80 or more)

## Built with
Python · FastAPI · Hugging Face Transformers · PyTorch · pyarabic

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```

`POST /analyze/` takes a `file` (mp3 or wav) and a `surah_number`.

---
Built by [Ahmed Mustafa](https://github.com/ahmedmostafa147)
