from fastapi import FastAPI, UploadFile, File, HTTPException, Form
import aiofiles
import hashlib
from transformers import pipeline
import pyarabic.araby as araby
import torch
from Levenshtein import distance
from functools import lru_cache
import json
import os
import re

app = FastAPI()
# تحميل قاعدة البيانات من ملف JSON
with open('quran.json', 'r', encoding='utf-8') as f:
    quran_data = json.load(f)

def load_model(model_path: str):
    device = 0 if torch.cuda.is_available() else 'cpu'
    pipe = pipeline(
        task="automatic-speech-recognition",
        model=model_path,
        chunk_length_s=30,
        device=device,
    )
    pipe.model.config.forced_decoder_ids = pipe.tokenizer.get_decoder_prompt_ids(language='ar', task="transcribe")
    return pipe

# تحميل نموذج Tarteel
tarteel_model = load_model(r'D:\AI Projects\whisper-base-ar-quran')

# تنظيف النص
def clean_text(text):
    # تنظيف النص
    text = text.strip()
    text = re.sub(r'[a-zA-Z]', ' ', text)
     # إزالة التشكيل
    text = araby.strip_tashkeel(text)
    # إزالة المدات
    text = araby.strip_tatweel(text)
    # إزالة المسافات الزائدة
    text = re.sub(' +', ' ', text).strip()
    # حذف الأرقام
    text = ''.join([i for i in text if not i.isdigit()])
    return text

def calculate_hash(file_path):
    hasher = hashlib.md5()
    with open(file_path, 'rb') as file:
        buf = file.read()
        hasher.update(buf)
    return hasher.hexdigest()

# كاش لتخزين نتائج التحليل المتكررة@lru_cache(maxsize=128)
def cached_analysis(file_path: str):
    # استخدام pipeline لاستخراج النص من الملف الصوتي
    result = tarteel_model(file_path)
    return result['text']


# التحقق من النص بناءً على رقم السورة
def verify_text(transcript: str, surah_number: int, quran_data: dict):
    # تنظيف النص المفرغ
    transcript_clean = clean_text(transcript)
    best_match = None
    min_errors = float('inf')

    # التحقق إذا كانت السورة موجودة في البيانات
    if str(surah_number) not in quran_data:
        return {"error": f"Surah number {surah_number} not found in Quran data."}

    # الحصول على الآيات الخاصة بالسورة المطلوبة
    verses = quran_data[str(surah_number)]

    for verse in verses:
        verse_clean = clean_text(verse['text'])
        errors = distance(transcript_clean, verse_clean)
        if errors < min_errors:
            min_errors = errors
            best_match = verse

    # حساب نسبة الخطأ بناءً على عدد الكلمات
    if best_match:
        error_rate = min_errors / len(best_match['text'].split())
        return {
            "correct_text": best_match['text'],
            "transcript": transcript,
            "error_rate": error_rate,
        }
    else:
        return {"error": "No match found."}


@app.post("/analyze/")
async def analyze_quran(file: UploadFile = File(...), surah_number: int = Form(...)):
    # التحقق من نوع الملف
    if not file.filename.endswith(('.mp3', '.wav')):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an audio file (mp3 or wav).")

    # التأكد من وجود المجلد "uploads"
    if not os.path.exists("uploads"):
        os.makedirs("uploads")

    # حفظ الملف مؤقتاً
    file_path = f"uploads/{file.filename}"
    async with aiofiles.open(file_path, 'wb') as out_file:
        while content := await file.read(1024):  # قراءة المحتوى وتخزينه تدريجياً
            await out_file.write(content)

    # حساب الـ hash للملف الصوتي
    file_hash = calculate_hash(file_path)

    # التحقق إذا كانت النتيجة متاحة في الكاش
    transcribed_text = cached_analysis(file_path)

    if not transcribed_text:
        raise HTTPException(status_code=500, detail="Transcription failed.")

    # مقارنة النصوص
    analysis_result = verify_text(transcribed_text, surah_number, quran_data)

    if "error" in analysis_result:
        raise HTTPException(status_code=400, detail=analysis_result["error"])

    # عرض النتائج
    return {"transcribed_text": transcribed_text, "correct_text": analysis_result["correct_text"], "error_rate": analysis_result["error_rate"]}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
