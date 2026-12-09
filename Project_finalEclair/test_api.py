from pathlib import Path

import requests

URL = 'http://127.0.0.1:8000/predict'

images = [p for p in sorted(Path('samples').iterdir())
          if p.suffix.lower() in ('.jpg', '.png')]

for path in images:
    with open(path, 'rb') as f:
        response = requests.post(URL, files={'file': (path.name, f)})
    best = response.json()['top3'][0]
    print('%-14s -> %-15s %.4f'
          % (path.name, best['label'], best['confidence']))
