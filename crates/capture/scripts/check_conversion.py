"""Fails unless the converted ONNX models match the official TFLite models on random inputs."""

import sys

import numpy as np
import onnxruntime as ort
import tensorflow as tf

TOLERANCE = 1e-3

worst = 0.0
for name, low in [("face_detector", -1.0), ("face_landmarks_detector", 0.0)]:
    interpreter = tf.lite.Interpreter(model_path=f"{sys.argv[1]}/{name}.tflite")
    interpreter.allocate_tensors()
    session = ort.InferenceSession(f"{sys.argv[2]}/{name}.onnx", providers=["CPUExecutionProvider"])
    spec = interpreter.get_input_details()[0]
    rng = np.random.default_rng(0)
    for _ in range(3):
        x = rng.uniform(low, 1.0, spec["shape"]).astype(np.float32)
        interpreter.set_tensor(spec["index"], x)
        interpreter.invoke()
        expected = {d["name"]: interpreter.get_tensor(d["index"]) for d in interpreter.get_output_details()}
        actual = session.run(None, {session.get_inputs()[0].name: x})
        for output, value in zip(session.get_outputs(), actual):
            delta = float(np.abs(value - expected[output.name]).max())
            worst = max(worst, delta)
    print(f"{name}: ok so far, max |onnx - tflite| = {worst:.2g}")
if worst > TOLERANCE:
    sys.exit(f"conversion differs by {worst:.2g} > {TOLERANCE}")
