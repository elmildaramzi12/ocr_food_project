import pytesseract
from PIL import Image

pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def run_tesseract(processed_image):
    pil_image = Image.fromarray(processed_image)
    config = '--oem 3 --psm 6'
    
    text = pytesseract.image_to_string(pil_image, config=config)
    data = pytesseract.image_to_data(
        pil_image, config=config,
        output_type=pytesseract.Output.DICT
    )

    confidences = [int(c) for c in data['conf'] if c != '-1']
    avg_confidence = round(sum(confidences) / len(confidences), 2) if confidences else 0

    return {
        "text": text.strip(),
        "confidence": avg_confidence,
        "engine": "tesseract"
    }