from google.cloud import vision
import io
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

def run_google_vision(image_path):
    client = vision.ImageAnnotatorClient()

    with io.open(image_path, 'rb') as image_file:
        content = image_file.read()

    image = vision.Image(content=content)
    response = client.text_detection(image=image)
    texts = response.text_annotations

    if texts:
        return {
            "text": texts[0].description.strip(),
            "confidence": 95.0,
            "engine": "google_vision"
        }
    
    return {
        "text": "",
        "confidence": 0,
        "engine": "google_vision"
    }