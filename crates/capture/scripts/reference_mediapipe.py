"""Compare capture-fixture anchors with Google's official MediaPipe FaceLandmarker.

    uv run --no-project --python 3.11 --with mediapipe python -P scripts/reference_mediapipe.py \
        face_landmarker.task clip.mp4 out/anchors.csv

The official runtime is the reference for the landmarks only. It does not reproduce Apple Vision.
"""

import csv
import sys

import cv2
import mediapipe as mp
import numpy as np

EYE_A = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_B = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466]
OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]


def main(task, video, anchors_csv):
    with open(anchors_csv) as f:
        ours = list(csv.DictReader(f))
    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=task),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_faces=2,
    )
    errors, disagree, frames = [], 0, 0
    capture = cv2.VideoCapture(video)
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            row = ours[frames]
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            faces = landmarker.detect_for_video(image, int(float(row["timestamp"]) * 1000)).face_landmarks
            frames += 1
            found = row["left_x"] != ""
            if (len(faces) == 1) != found:
                disagree += 1
                continue
            if not found:
                continue
            h, w = bgr.shape[:2]
            pts = np.array([[p.x * w, p.y * h] for p in faces[0]])
            ref = [pts[EYE_A].mean(0), pts[EYE_B].mean(0), pts[OUTER + INNER].mean(0)]
            got = np.array([[float(row[f"{n}_x"]), float(row[f"{n}_y"])] for n in ("left", "right", "mouth")])
            interocular = np.linalg.norm(ref[1] - ref[0])
            errors.append(np.linalg.norm(got - ref, axis=1) / interocular)
    errors = np.array(errors) * 100
    print(f"frames={frames} compared={len(errors)} face_presence_disagreements={disagree}")
    print("anchor error, % of inter-ocular distance   mean    p95    max")
    for i, name in enumerate(["image-left eye", "image-right eye", "mouth"]):
        e = errors[:, i]
        print(f"  {name:36s} {e.mean():6.2f} {np.percentile(e, 95):6.2f} {e.max():6.2f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
