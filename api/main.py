from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil, os, time

from preprocessing.pipeline import preprocess
from engine_selector.selector import select_engine
from ocr_engines.tesseract_wrapper import run_tesseract
from ocr_engines.google_wrapper import run_google_vision
from database.db import save_scan, get_all_scans, get_latest_scan

app = FastAPI(title="OCR Food Label Extractor")

# This allows your mobile webpage to talk to the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/", response_class=HTMLResponse)
async def read_index():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/extract")
async def extract_text(
    file: UploadFile = File(...),
    packaging_type: str = Form(default="unknown")
):
    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    start_time = time.time()

    try:
        processed, steps_applied = preprocess(temp_path)
        engine = select_engine(processed)

        if engine == "tesseract":
            result = run_tesseract(processed)
        else:
            result = run_google_vision(temp_path)

        processing_time = round(time.time() - start_time, 2)

        await save_scan(
            filename=file.filename,
            packaging_type=packaging_type,
            engine_used=result["engine"],
            extracted_text=result["text"],
            confidence=result["confidence"],
            preprocessing_steps=steps_applied,
            processing_time=processing_time
        )

        return JSONResponse(content={
            "engine_used": result["engine"],
            "extracted_text": result["text"],
            "confidence": result["confidence"],
            "processing_time_seconds": processing_time,
            "preprocessing_steps": steps_applied
        })

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/history")
async def get_history():
    scans = await get_all_scans()
    return JSONResponse(content={"scans": scans})


@app.get("/latest")
async def get_latest():
    scan = await get_latest_scan()
    return JSONResponse(content={"scan": scan})