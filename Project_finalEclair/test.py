from functools import partial
import keras


@keras.saving.register_keras_serializable(package="H5Compat")
class CompatMathOp(keras.layers.Layer):
    def __init__(self, op_name, name=None, trainable=True, dtype=None, **kwargs):
        super().__init__(name=name, trainable=trainable, dtype=dtype)
        self.op_name = op_name
        self.op_fn = getattr(keras.ops, op_name)

    def __call__(self, *args, **kwargs):
        if (
            len(args) == 1
            and isinstance(args[0], (list, tuple))
            and self.op_name in ("add", "subtract", "multiply", "maximum", "minimum")
        ):
            merge_cls = getattr(keras.layers, self.op_name.capitalize())
            return merge_cls()(*args, **kwargs)

        # แยก Tensor (ส่งแบบ positional) ออกจากค่าคงที่ float/int (ส่งแบบ keyword)
        tensors = []
        scalars = {}
        for i, val in enumerate(args):
            if keras.ops.is_tensor(val):
                tensors.append(val)
            else:
                scalars[f"__scalar_{i}"] = val
        kwargs.update(scalars)
        return super().__call__(*tensors, **kwargs)

    def call(self, *tensors, **kwargs):
        # จัดเรียง Tensor และค่าคงที่กลับเข้าตำแหน่งเดิมก่อนคำนวณ
        total_len = len(tensors) + sum(
            1 for k in kwargs if k.startswith("__scalar_")
        )
        rebuilt_args = []
        t_idx = 0
        for i in range(total_len):
            key = f"__scalar_{i}"
            if key in kwargs:
                rebuilt_args.append(kwargs.pop(key))
            else:
                rebuilt_args.append(tensors[t_idx])
                t_idx += 1
        return self.op_fn(*rebuilt_args, **kwargs)

    def get_config(self):
        config = super().get_config()
        config["op_name"] = self.op_name
        return config


MATH_OPS = {
    "TrueDivide": "true_divide",
    "FloorDivide": "floor_divide",
    "Divide": "divide",
    "Subtract": "subtract",
    "Add": "add",
    "Multiply": "multiply",
    "Power": "power",
    "Maximum": "maximum",
    "Minimum": "minimum",
    "Abs": "abs",
    "Sqrt": "sqrt",
    "Exp": "exp",
    "Log": "log",
    "Clip": "clip",
}

custom_objects = {
    cls_name: partial(CompatMathOp, op_name=op_name)
    for cls_name, op_name in MATH_OPS.items()
}

model = keras.models.load_model("models/cnn_model.h5", custom_objects=custom_objects)
print("โหลดโมเดลสำเร็จ")
    
#แปลงเป็นไฟล์ .keras เก็บไว้ใช้งานต่อ
model.save("model.keras")