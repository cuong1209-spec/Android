package com.aioir.dcptnafnet.model

/**
 * 5 loại suy thoái (5D All-in-One) theo đúng bài báo DCPT & Bảng 3 của bài Survey.
 */
enum class DegradationType(val id: String, val displayName: String, val datasetName: String) {
    DENOISE("denoise", "1. Khử nhiễu (Denoising σ=25)", "CBSD68"),
    DERAIN("derain", "2. Khử mưa (Deraining)", "Rain100L"),
    DEHAZE("dehaze", "3. Khử sương mù (Dehazing)", "SOTS-Outdoor"),
    DEBLUR("deblur", "4. Khử mờ chuyển động (Deblurring)", "GoPro"),
    LOWLIGHT("lowlight", "5. Tăng sáng (Low-Light Enhancement)", "LOL")
}

/**
 * 3 tình huống chạy mô hình trên Android theo đúng yêu cầu của thầy:
 * 1. Chạy hoàn toàn trên GPU
 * 2. Chạy một phần trên GPU (còn lại trên CPU)
 * 3. Chạy hoàn toàn trên CPU (XNNPACK)
 */
enum class ExecutionMode(val title: String, val description: String) {
    FULL_GPU(
        "Tình huống 1: Toàn bộ trên GPU",
        "Sử dụng TFLite GPUv2 Delegate cho toàn bộ đồ thị 256x256"
    ),
    PARTIAL_GPU_CPU(
        "Tình huống 2: Một phần GPU + Một phần CPU",
        "Chia tải hoặc giới hạn phân vùng delegate để kết hợp GPU và CPU"
    ),
    FULL_CPU(
        "Tình huống 3: Toàn bộ trên CPU",
        "Chạy hoàn toàn trên CPU đa luồng (4 threads + XNNPACK)"
    )
}

/**
 * Kết quả đo thời gian chạy cho từng tình huống (Warm-up 5 lần, chạy 50 lần lấy trung bình).
 */
data class BenchmarkMetrics(
    val mode: ExecutionMode,
    val supported: Boolean,
    val warmupRuns: Int = 5,
    val timedRuns: Int = 50,
    val meanLatencyMs: Double = 0.0,
    val minLatencyMs: Double = 0.0,
    val maxLatencyMs: Double = 0.0,
    val stdLatencyMs: Double = 0.0,
    val statusNote: String = ""
)

/**
 * Kết quả khôi phục một ảnh (gồm thông số PSNR và thời gian chạy từng mảnh 256x256).
 */
data class RestorationReport(
    val degradationType: DegradationType,
    val originalWidth: Int,
    val originalHeight: Int,
    val tileCount: Int,
    val totalRestoreTimeMs: Double,
    val meanPerTileMs: Double,
    val psnrBeforeDb: Double?,
    val psnrAfterDb: Double?
)

/**
 * Một đối tượng phát hiện bởi YOLO (hỗ trợ cả Object Detection và Instance Segmentation).
 */
data class YoloDetection(
    val classId: Int,
    val label: String,
    val confidence: Float,
    val x1: Float, // Tọa độ chuẩn hóa [0..1]
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val maskCoefficients: FloatArray? = null
)

/**
 * Báo cáo đánh giá YOLO (Detection & Segmentation) trước và sau khi khôi phục ảnh.
 */
data class YoloEvaluationSummary(
    val taskName: String, // "Object Detection" hoặc "Instance Segmentation"
    val gtObjectCount: Int,
    val degradedMatchedCount: Int,
    val restoredMatchedCount: Int,
    val map50Before: Double,
    val map50After: Double,
    val meanConfBefore: Double,
    val meanConfAfter: Double,
    val degradedDetections: List<YoloDetection>,
    val restoredDetections: List<YoloDetection>
)

