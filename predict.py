"""Detect faces in a photo and predict their emotions with the trained ResNet50 model.

Usage:
    python predict.py path/to/photo.jpg --model models/fer2013_resnet50.keras --meta models/fer2013_resnet50_meta.json
The annotated image is saved as <photo>_emotion.jpg.
"""
import argparse, json, os, sys
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from tensorflow.keras.applications.resnet50 import preprocess_input


def load_detector():
    path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(path)
    if detector.empty():
        sys.exit("Could not load the OpenCV face detector.")
    return detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", default="models/fer2013_resnet50.keras")
    ap.add_argument("--meta", default="models/fer2013_resnet50_meta.json")
    args = ap.parse_args()

    if not os.path.exists(args.model) or not os.path.exists(args.meta):
        sys.exit("Model files not found. Download them from the GitHub Releases page "
                 "and place them in the models/ folder (see README).")

    model = tf.keras.models.load_model(args.model, compile=False)
    meta = json.load(open(args.meta))
    class_names, size = meta["class_names"], meta["img_size"]

    img = ImageOps.exif_transpose(Image.open(args.image)).convert("RGB")
    rgb = np.asarray(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    eq = cv2.equalizeHist(gray)

    detector = load_detector()
    faces = detector.detectMultiScale(eq, 1.1, 5, minSize=(40, 40))
    if len(faces) == 0:
        faces = detector.detectMultiScale(eq, 1.05, 3, minSize=(30, 30))
    if len(faces) == 0:
        print("No face detected. Use a clear, front-facing, well-lit photo.")
        return

    out = rgb.copy()
    for i, (x, y, w, h) in enumerate(faces, 1):
        face = cv2.resize(gray[y:y + h, x:x + w], (size, size))
        face = cv2.cvtColor(face, cv2.COLOR_GRAY2RGB).astype("float32")
        probs = model.predict(preprocess_input(face[None]), verbose=0)[0]
        k = int(np.argmax(probs))
        print(f"Face {i}: {class_names[k]} ({probs[k] * 100:.1f}%)")
        t = max(2, rgb.shape[1] // 300)
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 80), t)
        cv2.putText(out, f"{class_names[k]} {probs[k] * 100:.0f}%", (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.6, rgb.shape[1] / 900), (0, 255, 80), max(2, t - 1))

    out_path = os.path.splitext(args.image)[0] + "_emotion.jpg"
    Image.fromarray(out).save(out_path)
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
