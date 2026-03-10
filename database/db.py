import motor.motor_asyncio
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

MONGO_URL = os.getenv("MONGO_URL")
client = motor.motor_asyncio.AsyncIOMotorClient(MONGO_URL)

db = client["ocr_food_db"]
scans_collection = db["scans"]

async def save_scan(filename, packaging_type, engine_used,
                    extracted_text, confidence,
                    preprocessing_steps, processing_time):
    document = {
        "filename": filename,
        "packaging_type": packaging_type,
        "engine_used": engine_used,
        "extracted_text": extracted_text,
        "confidence": confidence,
        "preprocessing_steps": preprocessing_steps,
        "processing_time_seconds": processing_time,
        "scanned_at": datetime.now().isoformat()
    }
    result = await scans_collection.insert_one(document)
    return str(result.inserted_id)

async def get_all_scans():
    scans = []
    async for scan in scans_collection.find({}, {"_id": 0}):
        scans.append(scan)
    return scans

async def get_latest_scan():
    scan = await scans_collection.find_one(
        {}, {"_id": 0},
        sort=[("scanned_at", -1)]
    )
    return scan