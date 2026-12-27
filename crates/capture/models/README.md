# Models

`face_detector.onnx` (BlazeFace short range) and `face_landmarks_detector.onnx` (Face Mesh V2) are format conversions of the two TFLite files inside Google's [`face_landmarker.task`](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task). Copyright Google LLC, licensed under the [Apache License 2.0](LICENSE-APACHE-2.0). The only change is the conversion from TFLite to ONNX with `scripts/convert_models.sh`.
