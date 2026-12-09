# Thư mục `assets/` của ứng dụng Android DCPT-NAFNet 5D

Sau khi chạy script chuyển đổi ở `python_pipeline/export_to_tflite.py` (trên Google Colab hoặc máy Local), bạn đặt 3 file `.tflite` vào thư mục này (hoặc chép vào điện thoại rồi bấm nút **"Nạp file .tflite"** ngay trên giao diện App):

1. `dcpt_nafnet_5d_fp32.tflite` — Mô hình khôi phục ảnh 5D DCPT-NAFNet (FP32, input `1×256×256×3`).
2. `yolo11n_float32.tflite` — Mô hình YOLO11n cho thao tác **Object Detection**.
3. `yolo11n-seg_float32.tflite` — Mô hình YOLO11n-seg cho thao tác **Instance Segmentation**.

Ngoài ra, bạn có thể thêm ảnh test thực tế từ 5 bộ dữ liệu vào:
- `assets/test_samples/denoise/` (CBSD68, đặt tên cặp `*_lq.png` và `*_gt.png`)
- `assets/test_samples/derain/` (Rain100L)
- `assets/test_samples/dehaze/` (SOTS)
- `assets/test_samples/deblur/` (GoPro)
- `assets/test_samples/lowlight/` (LOL)

