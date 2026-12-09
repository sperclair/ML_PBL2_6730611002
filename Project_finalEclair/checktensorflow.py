import json
import traceback
import h5py
import keras
from keras.src.ops.numpy import TrueDivide as KerasTrueDivide

MODEL_PATH = "models/cnn_model.h5"  # <-- แก้เป็น path ไฟล์ของคุณ

# 1. เช็กโครงสร้าง JSON ของ Op/Layer ที่ไม่ใช่ Layer มาตรฐานในไฟล์ .h5
print("=== 1. Non-Standard Layers / Ops Config ===")
with h5py.File(MODEL_PATH, "r") as f:
    raw_config = f.attrs.get("model_config")
    if isinstance(raw_config, bytes):
        raw_config = raw_config.decode("utf-8")
    model_config = json.loads(raw_config)

standard_layers = set(dir(keras.layers))

def inspect_layers(cfg):
    for layer in cfg.get("config", {}).get("layers", []):
        cls_name = layer.get("class_name")
        if cls_name not in standard_layers:
            print(json.dumps(layer, indent=2, ensure_ascii=False))
        if "layers" in layer.get("config", {}):
            inspect_layers(layer)

inspect_layers(model_config)

# 2. เช็กค่าที่ถูกส่งเข้า __call__ และดึง Full Traceback
print("\n=== 2. Call Args & Full Traceback ===")
class TrueDivide(KerasTrueDivide):
    def __call__(self, *args, **kwargs):
        print("DEBUG TrueDivide args:", args, "| kwargs:", kwargs)
        if len(args) == 2 and not keras.ops.is_tensor(args[1]):
            return super().__call__(args[0], x2=args[1], **kwargs)
        return super().__call__(*args, **kwargs)

try:
    model = keras.models.load_model(
        MODEL_PATH,
       custom_objects=custom_objects,
    )
    print("Loaded successfully!")
except Exception:
    traceback.print_exc()