# DCPT-NAFNet 5D All-in-One Image Restoration on Android

Bài tập lớn môn **Phát triển ứng dụng di động trên Android** — Triển khai mô hình khôi phục ảnh All-in-One **DCPT-NAFNet (ICLR 2025)** kết hợp đánh giá **YOLO (Object Detection & Instance Segmentation)** trên thiết bị Android bằng **Google LiteRT (TensorFlow Lite)**.

## Cấu trúc thư mục

- `AndroidApp/`: Ứng dụng Android (Kotlin + Jetpack Compose + LiteRT + GPU Delegate) gồm 3 màn hình:
  1. **Khôi phục ảnh 5D (`256×256` Tiling)**: hỗ trợ 5 loại suy thoái (Denoise $\sigma=25$, Derain, Dehaze, Deblur, Low-light), tự động chia ảnh lớn thành các mảnh `256×256`, khôi phục từng mảnh, ghép lại kích thước ban đầu và tính PSNR.
  2. **Benchmark GPU / GPU+CPU / CPU**: kiểm tra 3 chế độ phần cứng (Full GPU, Partial GPU + CPU, Full CPU XNNPACK), thực hiện warm-up 5 lần + đo 50 lần lấy trung bình (Mean / Min / Max / Std).
  3. **Đánh giá YOLO mAP@0.5**: chạy độc lập YOLO Object Detection và Instance Segmentation trước và sau khi khôi phục ảnh.
- `python_pipeline/`: Mã nguồn Python (chạy được trên Google Colab hoặc máy Local) để:
  - Nạp kiến trúc độc lập `DCPTNAFNet` (`dcpt_nafnet_arch.py`) không phụ thuộc `basicsr`.
  - Chạy khôi phục ảnh 5D dạng Tiling và tính PSNR/SSIM (`verify_and_restore.py`).
  - Xuất mô hình sang ONNX và TFLite FP32 (`export_to_tflite.py`, `Colab_DCPT_NAFNet_Export_and_Eval.ipynb`), kèm xuất `yolo11n_float32.tflite` và `yolo11n-seg_float32.tflite`.
- `sample_images_for_emulator/`: Bộ ảnh suy thoái mẫu cho cả 5 loại suy thoái.

## Trọng số mô hình (Pretrained Checkpoints)

Các file checkpoint (`.pth`, `.tflite`) có dung lượng lớn (> 100 MB) nên không lưu trực tiếp trên GitHub.
- Tải trọng số chính thức của DCPT từ repo tác giả: [MILab-PKU/dcpt](https://github.com/MILab-PKU/dcpt) (file `dcpt_nafnet_5d.pth`).
- Chạy `python_pipeline/export_to_tflite.py --export_yolo` (hoặc mở `Colab_DCPT_NAFNet_Export_and_Eval.ipynb` trên Google Colab) để tạo các file `.tflite`, sau đó chép vào `AndroidApp/app/src/main/assets/` hoặc nạp trực tiếp qua nút **"Nạp file .tflite"** trên ứng dụng.
