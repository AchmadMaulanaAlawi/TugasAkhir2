import os
import cv2
import torch
from pathlib import Path
from yolov5 import detect  # Pastikan YOLOv5 tersedia di sistem Anda

def create_test_list(image_dir, output_file):
    """
    Membuat file test.txt untuk gambar testing.
    Args:
        image_dir (str): Path ke folder gambar testing.
        output_file (str): Path ke file output test.txt.
    """
    with open(output_file, "w") as f:
        for image_name in os.listdir(image_dir):
            if image_name.endswith((".jpg", ".png", ".jpeg")):
                image_path = os.path.join(image_dir, image_name)
                f.write(f"{image_path}\n")
    print(f"File {output_file} telah dibuat.")

def visualize_predictions(image_dir, predictions_dir, output_dir):
    """
    Visualisasikan bounding box prediksi pada gambar testing.
    Args:
        image_dir (str): Path ke folder gambar testing.
        predictions_dir (str): Path ke folder hasil prediksi YOLO.
        output_dir (str): Path ke folder output visualisasi.
    """
    os.makedirs(output_dir, exist_ok=True)

    for pred_file in os.listdir(predictions_dir):
        if pred_file.endswith(".txt"):
            image_name = pred_file.replace(".txt", ".png")
            image_path = os.path.join(image_dir, image_name)
            pred_path = os.path.join(predictions_dir, pred_file)

            if not os.path.exists(image_path):
                print(f"Gambar {image_name} tidak ditemukan, melewati...")
                continue

            # Baca gambar
            image = cv2.imread(image_path)
            h, w, _ = image.shape

            # Baca prediksi
            with open(pred_path, "r") as f:
                lines = f.readlines()

            for line in lines:
                class_id, x_center, y_center, bbox_width, bbox_height, conf = map(float, line.split())

                # Denormalisasi koordinat bounding box
                x_center *= w
                y_center *= h
                bbox_width *= w
                bbox_height *= h

                # Hitung koordinat sudut kiri atas dan kanan bawah
                x1 = int(x_center - bbox_width / 2)
                y1 = int(y_center - bbox_height / 2)
                x2 = int(x_center + bbox_width / 2)
                y2 = int(y_center + bbox_height / 2)

                # Gambar bounding box
                color = (0, 255, 0)  # Warna hijau
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

                # Tampilkan ID kelas dan skor kepercayaan
                label = f"Class {int(class_id)}: {conf:.2f}"
                cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Simpan hasil visualisasi
            output_path = os.path.join(output_dir, image_name)
            cv2.imwrite(output_path, image)
            print(f"Saved visualization to {output_path}")

def test_yolo_model(image_dir, weights_path, output_dir):
    """
    Melakukan testing YOLO pada dataset tanpa anotasi.
    Args:
        image_dir (str): Path ke folder gambar testing.
        weights_path (str): Path ke file model YOLO (.pt).
        output_dir (str): Path ke folder output hasil prediksi.
    """
    # Jalankan prediksi YOLO
    detect.run(
        weights=weights_path,
        source=image_dir,
        imgsz=640,  # Ukuran input YOLO
        conf_thres=0.25,  # Confidence threshold
        iou_thres=0.45,  # IoU threshold
        save_txt=True,  # Simpan hasil sebagai file .txt
        save_conf=True,  # Simpan confidence score
        project=output_dir,  # Path ke output folder
        name="test_results",  # Subfolder untuk hasil prediksi
        exist_ok=True  # Jangan overwrite folder jika sudah ada
    )

    predictions_dir = os.path.join(output_dir, "test_results", "labels")
    visualize_predictions(image_dir, predictions_dir, os.path.join(output_dir, "visualized_predictions"))

# Konfigurasi
image_dir = "dataset/images/test/"
weights_path = "weights/yolov5s-seg.pt"
output_dir = "output/"

# Jalankan pipeline
create_test_list(image_dir, "dataset/test.txt")
test_yolo_model(image_dir, weights_path, output_dir)