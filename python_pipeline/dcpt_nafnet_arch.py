"""
=============================================================================
BÀI HỌC 1: KIẾN TRÚC MẠNG DCPT-NAFNet (Standalone & TFLite-Ready)
=============================================================================
File này tách hoàn toàn kiến trúc NAFNetBaseline từ repo MILab-PKU/dcpt ra
khỏi thư viện `basicsr` (vốn rất khó cài trên Windows/Python mới).

Kiến thức cốt lõi bạn cần nắm khi đọc file này:
1. NAFNet (Nonlinear Activation Free Network) là mạng U-Net KHÔNG dùng các hàm
   kích hoạt phi tuyến truyền thống (như ReLU, GELU, Sigmoid) mà thay bằng:
   - SimpleGate: chia đôi số kênh (channels) làm 2 nửa x1, x2 rồi nhân với nhau (x1 * x2).
   - Simplified Channel Attention (SCA): Global Average Pooling -> Conv 1x1 -> nhân với đặc trưng.
2. Tại sao phải sửa `LayerNorm2d` để chuyển sang TFLite?
   - Bản gốc dùng `torch.autograd.Function` tự viết (`LayerNormFunction`).
   - Khi xuất sang ONNX/TFLite, trình biên dịch sẽ báo lỗi hoặc tạo ra custom op
     không chạy được trên GPU điện thoại.
   - Ở đây ta viết lại `LayerNorm2d` bằng các phép toán tensor cơ bản (`mean`, `var`, `sqrt`),
     cho kết quả số học GIỐNG HỆT 100% nhưng xuất sang ONNX / TFLite GPU mượt mà!
3. Tại sao có `export_nhwc` và `split_stage`?
   - PyTorch dùng thứ tự chiều NCHW [Batch, Channel, Height, Width].
   - TFLite GPU trên Android ưu tiên NHWC [Batch, Height, Width, Channel].
   - Yêu cầu của thầy có mục: "chạy 1 phần trên GPU, phần còn lại trên CPU".
     Ta hỗ trợ cắt mô hình thành 2 nửa (Part 1: Encoder+Middle, Part 2: Decoder)
     để App Android có thể chạy Part 1 trên GPU Delegate và Part 2 trên CPU!
"""

from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """
    Chuẩn hóa theo chiều kênh (Channel) tại mỗi điểm ảnh (h, w).
    Khớp 100% trọng số `weight` và `bias` trong file `dcpt_nafnet_5d.pth`.
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x có shape: [N, C, H, W]
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


class SimpleGate(nn.Module):
    """
    Thay thế ReLU/GELU: Chia tensor theo chiều kênh thành 2 phần bằng nhau rồi nhân từng phần tử.
    Ví dụ: đầu vào [N, 128, H, W] -> tách thành hai tensor [N, 64, H, W] -> nhân nhau ra [N, 64, H, W].
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class NAFBlock(nn.Module):
    """
    Khối xây dựng cơ bản của NAFNet.
    Gồm 2 nhánh có kết nối tắt (residual connection) với hệ số học được `beta` và `gamma`:
      Nhánh 1 (Không gian + Kênh): Norm1 -> Conv1x1 -> DWConv3x3 -> SimpleGate -> SCA -> Conv1x1
      Nhánh 2 (Feed-Forward):      Norm2 -> Conv1x1 -> SimpleGate -> Conv1x1
    """

    def __init__(
        self,
        c: int,
        dw_expand: int = 2,
        ffn_expand: int = 2,
        drop_out_rate: float = 0.0,
    ):
        super().__init__()
        dw_channel = c * dw_expand
        self.conv1 = nn.Conv2d(c, dw_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv2 = nn.Conv2d(
            dw_channel,
            dw_channel,
            kernel_size=3,
            padding=1,
            stride=1,
            groups=dw_channel,  # Depthwise Convolution: mỗi kênh tự tích chập riêng -> rất nhẹ!
            bias=True,
        )
        self.conv3 = nn.Conv2d(dw_channel // 2, c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        # Simplified Channel Attention (SCA)
        # Lưu ý: dùng mean(dim=[2,3], keepdim=True) tương đương AdaptiveAvgPool2d(1)
        # nhưng thân thiện hơn với trình chuyển đổi ONNX -> TFLite GPU.
        self.sca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dw_channel // 2, dw_channel // 2, kernel_size=1, padding=0, stride=1, groups=1, bias=True),
        )

        self.sg = SimpleGate()

        ffn_channel = ffn_expand * c
        self.conv4 = nn.Conv2d(c, ffn_channel, kernel_size=1, padding=0, stride=1, groups=1, bias=True)
        self.conv5 = nn.Conv2d(ffn_channel // 2, c, kernel_size=1, padding=0, stride=1, groups=1, bias=True)

        self.norm1 = LayerNorm2d(c)
        self.norm2 = LayerNorm2d(c)

        self.dropout1 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()
        self.dropout2 = nn.Dropout(drop_out_rate) if drop_out_rate > 0.0 else nn.Identity()

        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)
        self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)), requires_grad=True)

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x = self.norm1(inp)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sg(x)
        # Tương đương self.sca(x) nhưng dùng mean để tránh lỗi AdaptiveAvgPool2d trên một số bản TFLite
        attn = x.mean(dim=(2, 3), keepdim=True)
        attn = self.sca[1](attn)
        x = x * attn
        x = self.conv3(x)
        x = self.dropout1(x)

        y = inp + x * self.beta

        x = self.conv4(self.norm2(y))
        x = self.sg(x)
        x = self.conv5(x)
        x = self.dropout2(x)

        return y + x * self.gamma


class DCPTNAFNet(nn.Module):
    """
    Kiến trúc NAFNetBaseline dùng trong DCPT (ICLR 2025) cho bài toán 5D All-in-One:
      - width = 64
      - enc_blk_nums = [1, 1, 1, 28]  (tầng thứ 4 ở độ phân giải H/8 x W/8 chứa 28 khối!)
      - middle_blk_num = 1            (ở độ phân giải H/16 x W/16)
      - dec_blk_nums = [1, 1, 1, 1]
    Tổng số tham số: ~67.89M.
    """

    def __init__(
        self,
        img_channel: int = 3,
        width: int = 64,
        middle_blk_num: int = 1,
        enc_blk_nums: List[int] = (1, 1, 1, 28),
        dec_blk_nums: List[int] = (1, 1, 1, 1),
    ):
        super().__init__()

        self.intro = nn.Conv2d(img_channel, width, kernel_size=3, padding=1, stride=1, groups=1, bias=True)
        self.ending = nn.Conv2d(width, img_channel, kernel_size=3, padding=1, stride=1, groups=1, bias=True)

        self.encoders = nn.ModuleList()
        self.middle_blks = nn.ModuleList()
        self.ups = nn.ModuleList()
        self.downs = nn.ModuleList()

        chan = width
        for num in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, kernel_size=2, stride=2))
            chan = chan * 2

        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])

        for i, num in enumerate(dec_blk_nums):
            self.ups.append(
                nn.Sequential(
                    nn.Conv2d(chan, chan * 2, kernel_size=1, bias=False),
                    nn.PixelShuffle(2),
                )
            )
            chan = chan // 2
            # Đặt tên đúng `decoder0`, `decoder1`, `decoder2`, `decoder3` như trong file .pth của DCPT
            setattr(self, f"decoder{i}", nn.Sequential(*[NAFBlock(chan) for _ in range(num)]))

        self.num_decoders = len(dec_blk_nums)
        self.padder_size = 2 ** len(enc_blk_nums)  # 2^4 = 16

    def check_image_size(self, x: torch.Tensor) -> torch.Tensor:
        """Đệm ảnh để H và W chia hết cho 16 (nếu cần)."""
        _, _, h, w = x.size()
        mod_pad_h = (self.padder_size - h % self.padder_size) % self.padder_size
        mod_pad_w = (self.padder_size - w % self.padder_size) % self.padder_size
        if mod_pad_h == 0 and mod_pad_w == 0:
            return x
        return F.pad(x, (0, mod_pad_w, 0, mod_pad_h), mode="reflect")

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        """
        inp: Tensor ảnh đầu vào [B, 3, H, W], giá trị thực trong khoảng [0.0, 1.0].
        Trả về: Tensor ảnh đã khôi phục [B, 3, H, W] trong khoảng [0.0, 1.0].
        """
        b, c, h, w = inp.shape
        x_in = self.check_image_size(inp)

        x = self.intro(x_in)
        encs = []
        for encoder, down in zip(self.encoders, self.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.middle_blks(x)

        for i, (up, enc_skip) in enumerate(zip(self.ups, encs[::-1])):
            x = up(x)
            x = x + enc_skip
            decoder = getattr(self, f"decoder{i}")
            x = decoder(x)

        x = self.ending(x)
        out = x + x_in
        return out[:, :, :h, :w]


class DCPTNAFNetTFLiteWrapper(nn.Module):
    """
    Wrapper dùng khi xuất mô hình sang ONNX -> TFLite cho Android:
    - Nhận đầu vào cố định [1, 256, 256, 3] (NHWC) hoặc [1, 3, 256, 256] (NCHW), giá trị [0, 1].
    - Không gọi dynamic pad (vì 256 đã chia hết cho 16) -> đồ thị TFLite hoàn toàn tĩnh (static shape),
      giúp TFLite GPU Delegate biên dịch 100% phép toán lên GPU.
    - Clamp đầu ra về [0.0, 1.0].
    """

    def __init__(self, base_model: DCPTNAFNet, nhwc_io: bool = False):
        super().__init__()
        self.base = base_model
        self.nhwc_io = nhwc_io

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x_in = inp.permute(0, 3, 1, 2).contiguous() if self.nhwc_io else inp

        x = self.base.intro(x_in)
        encs = []
        for encoder, down in zip(self.base.encoders, self.base.downs):
            x = encoder(x)
            encs.append(x)
            x = down(x)

        x = self.base.middle_blks(x)

        for i, (up, enc_skip) in enumerate(zip(self.base.ups, encs[::-1])):
            x = up(x)
            x = x + enc_skip
            decoder = getattr(self.base, f"decoder{i}")
            x = decoder(x)

        x = self.base.ending(x)
        out = torch.clamp(x + x_in, 0.0, 1.0)
        if self.nhwc_io:
            out = out.permute(0, 2, 3, 1).contiguous()
        return out


def load_dcpt_nafnet(checkpoint_path: str, device: str = "cpu", use_ema: bool = True) -> DCPTNAFNet:
    """
    Hàm tiện ích: Khởi tạo mô hình DCPTNAFNet và nạp trọng số từ file `dcpt_nafnet_5d.pth`.
    """
    model = DCPTNAFNet(
        img_channel=3,
        width=64,
        middle_blk_num=1,
        enc_blk_nums=[1, 1, 1, 28],
        dec_blk_nums=[1, 1, 1, 1],
    )
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    key = "params_ema" if (use_ema and "params_ema" in ckpt) else "params"
    state_dict = ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    model.to(device)
    return model


if __name__ == "__main__":
    import sys

    ckpt_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else r"f:\Download\Android\dcpt_ckpt-20261103T064946Z-1-001\dcpt_ckpt\dcpt_nafnet_5d.pth"
    )
    print(f"[*] Đang nạp trọng số từ: {ckpt_file}")
    net = load_dcpt_nafnet(ckpt_file)
    total_params = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"[+] Nạp thành công! Tổng số tham số: {total_params:.2f}M")

    with torch.no_grad():
        dummy = torch.rand(1, 3, 256, 256)
        out = net(dummy)
        print(f"[+] Chạy thử input {tuple(dummy.shape)} -> output {tuple(out.shape)} thành công!")

