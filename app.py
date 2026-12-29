import os
import gradio as gr
import numpy as np
from ultralytics import YOLO

# Tải mô hình cơ bản (nếu có file weights riêng, thay tên file/đường dẫn phù hợp)
model = YOLO("yolov8n.pt")


def nhan_dien_va_dem(image):
    if image is None:
        return None, "Chưa có ảnh đầu vào."

    results = model(image)
    annotated = results[0].plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    boxes = results[0].boxes
    names = model.names
    counts = {}

    if boxes is not None and boxes.cls is not None:
        for cls_id in boxes.cls.cpu().numpy().astype(int):
            label = names.get(cls_id, str(cls_id))
            counts[label] = counts.get(label, 0) + 1

    tong = sum(counts.values())
    if tong == 0:
        summary = "Không phát hiện đối tượng nào."
    else:
        chi_tiet = ", ".join(f"{k}: {v}" for k, v in sorted(counts.items()))
        summary = f"Tổng số phát hiện: {tong} ({chi_tiet})"

    return annotated_rgb, summary


demo = gr.Interface(
    fn=nhan_dien_va_dem,
    inputs=gr.Image(type="numpy", label="Tải ảnh lên"),
    outputs=[
        gr.Image(type="numpy", label="Ảnh kết quả"),
        gr.Textbox(label="Thống kê đếm"),
    ],
    title="Nhận diện & đếm đối tượng",
    description="Bản mẫu chạy trên máy chủ Gradio / Hugging Face Spaces.",
)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
if __name__ == "__main__":
   import os

port = int(os.environ.get("PORT", 7860))
demo.launch(server_name="0.0.0.0", server_port=port)
