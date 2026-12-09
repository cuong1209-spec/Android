"""
=============================================================================
BÀI HỌC 2: KHÔI PHỤC ẢNH BẰNG CHIA MẢNH 256x256 (TILING) & ĐO PSNR/SSIM
=============================================================================
Yêu cầu của thầy:
- Mô hình TFLite nhận đầu vào cố định 256x256.
- Nếu ảnh test có kích thước khác 256x256 (ví dụ 720x1280 hay 512x512):
  1) Đệm (pad) ảnh lên kích thước chia hết cho bước nhảy (stride).
  2) Cắt ảnh thành các mảnh (tiles) 256x256.
  3) Đưa từng mảnh qua mô hình để khôi phục.
  4) Ghép các mảnh lại thành ảnh có kích thước như ban đầu.

Mẹo kỹ thuật:
- Bạn có thể chọn `overlap = 0` (cắt các ô 256x256 liền kề không chồng lấp, nhanh nhất)
  hoặc `overlap = 32` (các ô chồng mép 32px và trộn tuyến tính vùng biên để xóa vết ghép).
- Logic cắt/ghép mảnh dưới đây giống hệt logic trong file `ImageTilingProcessor.kt` trên Android!
"""

import argparse
import glob
import math
import os
import time
from typing import Callable, Tuple

import numpy as np
from PIL import Image


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Tính chỉ số PSNR (Peak Signal-to-Noise Ratio) giữa 2 ảnh RGB uint8 [0..255].
    Công thức: PSNR = 10 * log10(255^2 / MSE).
    PSNR càng cao -> ảnh khôi phục càng giống ảnh sạch gốc (thường 25-38 dB).
    """
    mse = np.mean((img1.astype(np.float64) - img2.astype(np.float64)) ** 2)
    if mse < 1e-10:
        return 100.0
    return float(10.0 * math.log10((255.0 ** 2) / mse))


def compute_ssim_simple(img1: np.ndarray, img2: np.ndarray) -> float:
    """
    Tính xấp xỉ SSIM (Structural Similarity Index) trên toàn ảnh RGB [0..255].
    Giá trị nằm trong [-1, 1], càng gần 1.0 ảnh càng giữ tốt cấu trúc.
    """
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = x.mean()
    mu_y = y.mean()
    sigma_x = ((x - mu_x) ** 2).mean()
    sigma_y = ((y - mu_y) ** 2).mean()
    sigma_xy = ((x - mu_x) * (y - mu_y)).mean()
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x ** 2 + mu_y ** 2 + c1) * (sigma_x + sigma_y + c2)
    )
    return float(ssim)


def restore_with_tiling(
    img_rgb_float: np.ndarray,
    tile_runner: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 256,
    overlap: int = 0,
) -> Tuple[np.ndarray, int]:
    """
    Cắt ảnh `img_rgb_float` (H, W, 3) giá trị [0.0, 1.0] thành các mảnh `tile_size x tile_size`,
    gọi `tile_runner(tile)` cho từng mảnh, rồi ghép lại thành ảnh (H, W, 3).

    Trả về: (ảnh đã khôi phục [H, W, 3], tổng số mảnh 256x256 đã chạy).
    """
    h, w, c = img_rgb_float.shape
    stride = tile_size - overlap
    assert stride > 0, "overlap phải nhỏ hơn tile_size"

    # Tính số bước theo chiều dọc (rows) và chiều ngang (cols)
    n_rows = max(1, math.ceil((max(h, tile_size) - overlap) / stride))
    n_cols = max(1, math.ceil((max(w, tile_size) - overlap) / stride))

    padded_h = (n_rows - 1) * stride + tile_size
    padded_w = (n_cols - 1) * stride + tile_size

    pad_bottom = padded_h - h
    pad_right = padded_w - w

    # Đệm gương (reflect) để biên ảnh không bị viền đen
    padded = np.pad(
        img_rgb_float,
        ((0, pad_bottom), (0, pad_right), (0, 0)),
        mode="reflect",
    )

    output_sum = np.zeros_like(padded, dtype=np.float32)
    weight_map = np.zeros((padded_h, padded_w, 1), dtype=np.float32)

    # Trọng số cho mỗi mảnh (nếu overlap > 0 có thể làm mượt vùng biên)
    tile_weight = np.ones((tile_size, tile_size, 1), dtype=np.float32)

    num_tiles = 0
    for r in range(n_rows):
        for col in range(n_cols):
            y0 = r * stride
            x0 = col * stride
            tile = padded[y0 : y0 + tile_size, x0 : x0 + tile_size, :]
            restored_tile = tile_runner(tile)
            output_sum[y0 : y0 + tile_size, x0 : x0 + tile_size, :] += restored_tile * tile_weight
            weight_map[y0 : y0 + tile_size, x0 : x0 + tile_size, :] += tile_weight
            num_tiles += 1

    restored = output_sum / np.maximum(weight_map, 1e-6)
    restored = np.clip(restored[:h, :w, :], 0.0, 1.0)
    return restored, num_tiles


def create_synthetic_5d_samples(out_dir: str) -> None:
    """
    Tạo nhanh bộ ảnh mẫu 5 loại suy thoái (Noise, Rain, Haze, Motion Blur, Low-Light)
    kèm ảnh sạch gốc (Ground Truth) để bạn có thể chạy thử ngay cả khi chưa tải bộ dataset lớn!
    """
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # Tạo một ảnh sạch tổng hợp có hình học rõ ràng, màu sắc đa dạng (512x512)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gt = np.zeros((h, w, 3), dtype=np.float32)
    gt[..., 0] = 0.25 + 0.35 * (xx / w)
    gt[..., 1] = 0.30 + 0.40 * (yy / h)
    gt[..., 2] = 0.55 - 0.25 * (xx / w)

    # Vẽ vài hình chữ nhật và hình tròn sắc nét để dễ quan sát hiệu quả khôi phục
    gt[80:220, 70:230] = [0.90, 0.25, 0.20]
    gt[260:430, 90:260] = [0.20, 0.75, 0.35]
    circle = (xx - 370) ** 2 + (yy - 180) ** 2 < 85 ** 2
    gt[circle] = [0.95, 0.85, 0.20]
    checker = (((xx // 24) + (yy // 24)) % 2 == 0) & (xx > 280) & (yy > 280)
    gt[checker] = [0.92, 0.92, 0.95]
    gt_u8 = np.clip(gt * 255.0, 0, 255).astype(np.uint8)

    # 1. Denoising (Gaussian noise sigma = 25)
    noisy = np.clip(gt + rng.normal(0, 25.0 / 255.0, gt.shape), 0.0, 1.0)

    # 2. Deraining (Thêm các vệt mưa chéo)
    rainy = gt.copy()
    for _ in range(450):
        ry = int(rng.integers(0, h - 25))
        rx = int(rng.integers(0, w - 8))
        length = int(rng.integers(12, 24))
        for k in range(length):
            rainy[min(h - 1, ry + k), min(w - 1, rx + k // 3)] = np.clip(
                rainy[min(h - 1, ry + k), min(w - 1, rx + k // 3)] + 0.45, 0.0, 1.0
            )

    # 3. Dehazing (Mô hình tán xạ khí quyển: I = J * t + A * (1 - t))
    t_map = 0.42 + 0.25 * np.exp(-((xx - w / 2) ** 2 + (yy - h / 2) ** 2) / (2 * 220 ** 2))[..., None]
    airlight = np.array([0.88, 0.90, 0.93], dtype=np.float32)
    hazy = np.clip(gt * t_map + airlight * (1.0 - t_map), 0.0, 1.0)

    # 4. Motion Deblurring (Trung bình trượt ngang 11 pixel)
    kernel_len = 11
    blurry = np.zeros_like(gt)
    for shift in range(kernel_len):
        blurry += np.roll(gt, shift - kernel_len // 2, axis=1) / kernel_len

    # 5. Low-Light (Giảm sáng phi tuyến + nhiễu nhẹ)
    lowlight = np.clip((gt ** 2.6) * 0.28 + rng.normal(0, 3.0 / 255.0, gt.shape), 0.0, 1.0)

    samples = {
        "denoise": noisy,
        "derain": rainy,
        "dehaze": hazy,
        "deblur": blurry,
        "lowlight": lowlight,
    }

    for name, deg in samples.items():
        task_dir = os.path.join(out_dir, name)
        os.makedirs(task_dir, exist_ok=True)
        Image.fromarray(gt_u8).save(os.path.join(task_dir, "sample_01_gt.png"))
        deg_u8 = np.clip(deg * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(deg_u8).save(os.path.join(task_dir, "sample_01_lq.png"))

    print(f"[+] Đã tạo 5 bộ ảnh mẫu (5 loại suy thoái) tại: {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Chạy khôi phục ảnh 5D với DCPT-NAFNet (Tiling 256x256)")
    parser.add_argument(
        "--ckpt",
        default=r"f:\Download\Android\dcpt_ckpt-20261103T064946Z-1-001\dcpt_ckpt\dcpt_nafnet_5d.pth",
        help="Đường dẫn tới file dcpt_nafnet_5d.pth",
    )
    parser.add_argument("--data_dir", default="sample_test_5d", help="Thư mục chứa 5 loại ảnh test")
    parser.add_argument("--out_dir", default="outputs_restored", help="Thư mục lưu ảnh sau khôi phục")
    parser.add_argument("--tile_size", type=int, default=256)
    parser.add_argument("--overlap", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch
    from dcpt_nafnet_arch import load_dcpt_nafnet

    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"[*] Thiết bị chạy: {device}")
    model = load_dcpt_nafnet(args.ckpt, device=device)

    if not os.path.exists(args.data_dir):
        create_synthetic_5d_samples(args.data_dir)

    def pytorch_tile_runner(tile_rgb: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            tensor = torch.from_numpy(tile_rgb.transpose(2, 0, 1)).unsqueeze(0).float().to(device)
            out = model(tensor)
            out_np = out.squeeze(0).cpu().numpy().transpose(1, 2, 0)
            return np.clip(out_np, 0.0, 1.0)

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = ["denoise", "derain", "dehaze", "deblur", "lowlight"]

    print("\n" + "=" * 78)
    print(f"{'Loại suy thoái':<15} | {'Ảnh':<18} | {'PSNR trước -> sau (dB)':<24} | {'Thời gian'}")
    print("=" * 78)

    for task in tasks:
        task_in = os.path.join(args.data_dir, task)
        if not os.path.isdir(task_in):
            continue
        task_out = os.path.join(args.out_dir, task)
        os.makedirs(task_out, exist_ok=True)

        lq_files = sorted(glob.glob(os.path.join(task_in, "*_lq.*")))
        if not lq_files:
            lq_files = sorted(glob.glob(os.path.join(task_in, "*.png")) + glob.glob(os.path.join(task_in, "*.jpg")))

        for lq_path in lq_files:
            fname = os.path.basename(lq_path)
            lq_u8 = np.array(Image.open(lq_path).convert("RGB"))
            lq_f = lq_u8.astype(np.float32) / 255.0

            t0 = time.perf_counter()
            restored_f, n_tiles = restore_with_tiling(
                lq_f, pytorch_tile_runner, tile_size=args.tile_size, overlap=args.overlap
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            restored_u8 = np.clip(restored_f * 255.0 + 0.5, 0, 255).astype(np.uint8)

            save_path = os.path.join(task_out, fname.replace("_lq", "_restored"))
            Image.fromarray(restored_u8).save(save_path)

            gt_candidate = lq_path.replace("_lq", "_gt")
            if os.path.exists(gt_candidate) and gt_candidate != lq_path:
                gt_u8 = np.array(Image.open(gt_candidate).convert("RGB"))
                psnr_before = compute_psnr(lq_u8, gt_u8)
                psnr_after = compute_psnr(restored_u8, gt_u8)
                psnr_str = f"{psnr_before:5.2f} -> {psnr_after:5.2f} dB"
            else:
                psnr_str = "N/A (không có ảnh GT)"

            print(f"{task:<15} | {fname:<18} | {psnr_str:<24} | {dt_ms:6.1f} ms ({n_tiles} mảnh)")


if __name__ == "__main__":
    main()

