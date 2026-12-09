import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / 'models' / 'Cat_Breed_CNN' / '1'  # โฟลเดอร์ที่ได้จาก model.export()
LABELS_PATH = BASE_DIR / 'models' / 'labels.json'

# โหลด SavedModel และดึง signature สำหรับทำนายผล
loaded = tf.saved_model.load(str(MODEL_PATH))
infer = loaded.signatures['serving_default']

LABELS = json.loads(LABELS_PATH.read_text(encoding='utf-8'))
INPUT_KEY = list(infer.structured_input_signature[1].keys())[0]
IMAGE_SIZE = 256, 256

print('Model loaded : %s, input %s, %d classes'
      % (MODEL_PATH.name, IMAGE_SIZE, len(LABELS)))


def preprocess(image):
    height, width = IMAGE_SIZE
    image = image.convert('RGB').resize((width, height), Image.BILINEAR)
    x = np.asarray(image, dtype='float32')
    return np.expand_dims(x, axis=0)


def predict_image(image, top_k=3):
    x = tf.constant(preprocess(image))
    outputs = infer(**{INPUT_KEY: x})
    probs = list(outputs.values())[0].numpy()[0]

    best = np.argsort(probs)[::-1][:top_k]
    print(best.shape, probs[best].shape)
    for i in best: print( i)

    return [{'label': LABELS[i], 'confidence': round(float(probs[i]), 4)}
            for i in best]