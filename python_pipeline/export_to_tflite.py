"""
=============================================================================
BÀI HỌC 3: CHUYỂN ĐỔI PYTORCH -> ONNX -> TFLITE FP32 & KIỂM CHỨNG ĐỘ CHÍNH XÁC
=============================================================================
Yêu cầu của thầy:
1. Chuyển mô hình đã huấn luyện sang file `.tflite` định dạng `fp32`, áp dụng input ảnh `256x256`.
2. Kiểm tra trên di động Android 3 tình huống:
   - Chạy hoàn toàn trên GPU
   - Chạy một phần trên GPU (còn lại trên CPU)
   - Chạy hoàn toàn trên CPU
3. Kết hợp với YOLO (Detection và Segmentation) để đo mAP trước và sau khi khôi phục ảnh.

Script này hỗ trợ:
- Xuất mô hình `dcpt_nafnet_5d_fp32.tflite` với input chuẩn `[1, 256, 256, 3]` (NHWC, float32 trong [0, 1]).
- Kiểm chứng sai số tuyệt đối (Max Abs Diff) và độ lệch PSNR giữa PyTorch gốc và TFLite vừa xuất.
- Xuất cả YOLO11n Detection (`yolo11n_float32.tflite`) và YOLO11n Segmentation (`yolo11n-seg_float32.tflite`)
  để chép trực tiếp vào thư mục `app/src/main/assets/` hoặc bộ nhớ điện thoại!
"""

import argparse
import os
import shutil
import subprocess
import sys
import numpy as np


def export_onnx(
    ckpt_path: str,
    onnx_path: str,
    input_size: int = 256,
    nhwc_io: bool = False,
) -> None:
    import torch
    from dcpt_nafnet_arch import DCPTNAFNetTFLiteWrapper, load_dcpt_nafnet

    print(f"[1/3] Đang nạp checkpoint PyTorch: {ckpt_path}")
    base_model = load_dcpt_nafnet(ckpt_path, device="cpu", use_ema=True)
    wrapper = DCPTNAFNetTFLiteWrapper(base_model, nhwc_io=nhwc_io).eval()

    dummy_shape = (1, input_size, input_size, 3) if nhwc_io else (1, 3, input_size, input_size)
    dummy_input = torch.rand(*dummy_shape, dtype=torch.float32)

    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    print(f"[2/3] Đang xuất sang ONNX (opset 17, input {dummy_shape}) -> {onnx_path}")
    with torch.no_grad():
        torch.onnx.export(
            wrapper,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=17,
            do_constant_folding=True,
            input_names=["input_rgb"],
            output_names=["restored_rgb"],
        )
    size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"[+] Đã xuất ONNX thành công! Dung lượng: {size_mb:.1f} MB")


def convert_onnx_to_tflite(onnx_path: str, out_tflite_path: str) -> None:
    """
    Sử dụng `onnx2tf` để chuyển ONNX (NCHW) sang TFLite FP32 (tự động chuyển sang NHWC [1, 256, 256, 3]
    chuẩn của TFLite GPU Delegate). Nếu máy có cài `ai_edge_torch`, cũng hỗ trợ xuất trực tiếp.
    """
    out_dir = os.path.join(os.path.dirname(os.path.abspath(out_tflite_path)), "saved_model_tmp")
    os.makedirs(out_dir, exist_ok=True)

    print(f"[3/3] Đang chuyển ONNX -> TFLite FP32 bằng onnx2tf...")
    cmd = [
        sys.executable,
        "-m",
        "onnx2tf",
        "-i",
        onnx_path,
        "-o",
        out_dir,
        "-non_verbose",
    ]
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            "Không chạy được `onnx2tf`. Hãy cài đặt bằng lệnh:\n"
            "  pip install onnx onnx2tf tensorflow sng4onnx onnx-graphsurgeon psutil ai-edge-litert"
        )

    # Tìm file *_float32.tflite do onnx2tf sinh ra
    candidates = [
        os.path.join(out_dir, f)
        for f in os.listdir(out_dir)
        if f.endswith("_float32.tflite") or f.endswith(".tflite")
    ]
    if not candidates:
        raise FileNotFoundError(f"Không tìm thấy file .tflite trong {out_dir}")

    candidates.sort(key=lambda p: ("_float32.tflite" not in p, len(p)))
    shutil.copyfile(candidates[0], out_tflite_path)
    size_mb = os.path.getsize(out_tflite_path) / (1024 * 1024)
    print(f"[+] Đã tạo file TFLite FP32: {out_tflite_path} ({size_mb:.1f} MB)")


def verify_pytorch_vs_tflite(ckpt_path: str, tflite_path: str, input_size: int = 256) -> None:
    """
    Chạy cùng một mảnh ảnh 256x256 qua cả PyTorch và TFLite FP32 để kiểm tra:
    - Thứ tự chiều Input/Output của TFLite.
    - Sai số cực đại (Max Absolute Error) và PSNR giữa 2 phiên bản.
    """
    import torch
    from dcpt_nafnet_arch import load_dcpt_nafnet
    from verify_and_restore import compute_psnr

    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf
        Interpreter = tf.lite.Interpreter

    rng = np.random.default_rng(123)
    sample_hwc = rng.uniform(0.0, 1.0, size=(input_size, input_size, 3)).astype(np.float32)

    # 1. Chạy PyTorch
    pt_model = load_dcpt_nafnet(ckpt_path, device="cpu", use_ema=True)
    with torch.no_grad():
        inp_nchw = torch.from_numpy(sample_hwc.transpose(2, 0, 1)).unsqueeze(0)
        pt_out = torch.clamp(pt_model(inp_nchw), 0.0, 1.0).squeeze(0).numpy().transpose(1, 2, 0)

    # 2. Chạy TFLite
    interp = Interpreter(model_path=tflite_path, num_threads=4)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    in_shape = tuple(in_det["shape"])
    out_shape = tuple(out_det["shape"])
    print(f"[*] TFLite Input shape : {in_shape}, dtype={in_det['dtype']}")
    print(f"[*] TFLite Output shape: {out_shape}, dtype={out_det['dtype']}")

    if in_shape == (1, input_size, input_size, 3):
        tf_in = sample_hwc[None, ...]
    else:
        tf_in = sample_hwc.transpose(2, 0, 1)[None, ...]

    interp.set_tensor(in_det["index"], tf_in)
    interp.invoke()
    tf_out = interp.get_tensor(out_det["index"])[0]
    if tf_out.shape == (3, input_size, input_size):
        tf_out = tf_out.transpose(1, 2, 0)

    max_diff = float(np.max(np.abs(pt_out - tf_out)))
    mean_diff = float(np.mean(np.abs(pt_out - tf_out)))
    psnr_pt_tf = compute_psnr(
        np.clip(pt_out * 255.0, 0, 255),
        np.clip(tf_out * 255.0, 0, 255),
    )
    print(f"[+] Sai số trung bình |PyTorch - TFLite|: {mean_diff:.6e}")
    print(f"[+] Sai số cực đại    |PyTorch - TFLite|: {max_diff:.6e}")
    print(f"[+] PSNR tương đương giữa PyTorch & TFLite: {psnr_pt_tf:.2f} dB (> 50 dB là trùng khớp hoàn hảo!)")


def export_yolo_tflite(out_dir: str) -> None:
    """
    Xuất 2 mô hình YOLO cho yêu cầu đánh giá của thầy:
    1) Object Detection: `yolo11n.pt` -> `yolo11n_float32.tflite`
    2) Instance Segmentation: `yolo11n-seg.pt` -> `yolo11n-seg_float32.tflite`
    """
    from ultralytics import YOLO

    os.makedirs(out_dir, exist_ok=True)
    for model_name, target_name in [
        ("yolo11n.pt", "yolo11n_float32.tflite"),
        ("yolo11n-seg.pt", "yolo11n-seg_float32.tflite"),
    ]:
        print(f"[*] Đang xuất {model_name} sang TFLite FP32 (input 640x640)...")
        yolo = YOLO(model_name)
        exported_path = yolo.export(format="tflite", imgsz=640, half=False)
        dst = os.path.join(out_dir, target_name)
        shutil.copyfile(exported_path, dst)
        print(f"[+] Đã lưu: {dst} ({os.path.getsize(dst) / (1024*1024):.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description="Chuyển đổi DCPT-NAFNet và YOLO sang TFLite FP32 cho Android")
    parser.add_argument(
        "--ckpt",
        default=r"f:\Download\Android\dcpt_ckpt-20261103T064946Z-1-001\dcpt_ckpt\dcpt_nafnet_5d.pth",
    )
    parser.add_argument("--out_dir", default="exported_models")
    parser.add_argument("--input_size", type=int, default=256)
    parser.add_argument("--export_yolo", action="store_true", help="Xuất thêm YOLO11n detect & seg sang TFLite")
    parser.add_argument("--onnx_only", action="store_true", help="Chỉ xuất file ONNX")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    onnx_path = os.path.join(args.out_dir, f"dcpt_nafnet_5d_{args.input_size}.onnx")
    tflite_path = os.path.join(args.out_dir, "dcpt_nafnet_5d_fp32.tflite")

    export_onnx(args.ckpt, onnx_path, input_size=args.input_size, nhwc_io=False)
    if not args.onnx_only:
        convert_onnx_to_tflite(onnx_path, tflite_path)
        verify_pytorch_vs_tflite(args.ckpt, tflite_path, input_size=args.input_size)

    if args.export_yolo:
        export_yolo_tflite(args.out_dir)


if __name__ == "__main__":
    main()

