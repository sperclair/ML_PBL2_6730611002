import io
import time
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from app import model

STATIC_DIR = Path(__file__).resolve().parent / 'static'

app = FastAPI(title='ML2026 Image Classifier')


@app.get('/')
def home():
    return FileResponse(STATIC_DIR / 'index.html')


@app.get('/health')
def health():
    return {'status': 'ok', 'model': model.MODEL_PATH.name}


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    try:
        image = Image.open(io.BytesIO(data))
    except UnidentifiedImageError:
        raise HTTPException(status_code=400,
                            detail='The uploaded file is not an image.')
    start = time.time()
    top3 = model.predict_image(image)
    elapsed = round((time.time() - start) * 1000)
    return {'filename': file.filename, 'top3': top3, 'time_ms': elapsed}
