from fastapi import FastAPI, UploadFile, File, HTTPException, Form
import aiofiles
from transformers import pipeline
import pyarabic.araby as araby
import torch
import os
from fuzzywuzzy import fuzz
import csv

app = FastAPI()

# تحميل قاعدة البيانات من ملف CSV
def load_quran_data(csv_file: str):
    quran_data = {}
    with open(csv_file, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            surah_number = str(row['sorah'])
            ayah_number = str(row['ayah'])
            verse_text = row['text']
            if surah_number not in quran_data:
                quran_data[surah_number] = []
            quran_data[surah_number].append({
                "ayah_number": ayah_number,
                "text": verse_text
            })
    return quran_data

# استخدام الملف CSV
quran_data = load_quran_data('ayah_text.csv')

# تحميل النموذج
def load_model():
    pipe = pipeline(
        task="automatic-speech-recognition",
        model="tarteel-ai/whisper-base-ar-quran",
        chunk_length_s=30,
        device=0 if torch.cuda.is_available() else -1
    )
    return pipe

# تعريف النموذج
tarteel_model = load_model()

# دالة تحليل الصوت
def analyze_audio(file_path: str):
    result = tarteel_model(file_path)
    return result['text']

SIMILARITY_THRESHOLD = 80  # تحديد العتبة

# دالة للتحقق من النص
def verify_text(transcript: str, surah_number: int, quran_data: dict):
    transcript_clean = araby.strip_tashkeel(transcript)
    best_match = None
    highest_similarity = 0
    verses = quran_data.get(str(surah_number), [])
    for verse in verses:
        verse_clean = araby.strip_tashkeel(verse['text'])
        similarity = fuzz.ratio(transcript_clean, verse_clean)
        if similarity > highest_similarity and similarity >= SIMILARITY_THRESHOLD:
            highest_similarity = similarity
            best_match = {
                "text": verse_clean,
                "ayah_number": verse['ayah_number']
            }
    return {
        "correct_text": best_match['text'] if best_match else None,
        "transcribed_text": transcript,
        "similarity": highest_similarity,
        "ayah_number": best_match['ayah_number'] if best_match else None
    }

@app.post("/analyze/")
async def analyze_quran(file: UploadFile = File(...), surah_number: int = Form(...)):
    # التحقق من نوع الملف
    if not file.filename.endswith(('.mp3', '.wav')):
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload an audio file (mp3 or wav).")

    # استخدام الملفات المؤقتة
    async with aiofiles.tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        while content := await file.read(1024):
            await tmp_file.write(content)
        file_path = tmp_file.name

    try:
        # استخراج النص من الملف الصوتي
        transcribed_text = analyze_audio(file_path)
        if not transcribed_text:
            raise HTTPException(status_code=500, detail="Transcription failed.")

        # مقارنة النصوص
        analysis_result = verify_text(transcribed_text, surah_number, quran_data)

        return {
            "transcribed_text": transcribed_text,
            "correct_text": analysis_result["correct_text"],
            "similarity": analysis_result["similarity"],
            "ayah_number": analysis_result["ayah_number"]
        }
    finally:
        # حذف الملف المؤقت بعد الاستخدام
        os.remove(file_path)
