package com.aioir.dcptnafnet.ui

import android.app.Application
import android.content.ContentValues
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Environment
import android.provider.MediaStore
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.aioir.dcptnafnet.core.DcptNafNetEngine
import com.aioir.dcptnafnet.core.ImageTilingProcessor
import com.aioir.dcptnafnet.core.SampleTestImageProvider
import com.aioir.dcptnafnet.core.YoloEvaluator
import com.aioir.dcptnafnet.model.BenchmarkMetrics
import com.aioir.dcptnafnet.model.DegradationType
import com.aioir.dcptnafnet.model.ExecutionMode
import com.aioir.dcptnafnet.model.RestorationReport
import com.aioir.dcptnafnet.model.YoloEvaluationSummary
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch

data class AppUiState(
    val selectedDegradation: DegradationType = DegradationType.DENOISE,
    val sampleList: List<SampleTestImageProvider.TestSamplePair> = emptyList(),
    val selectedSampleIndex: Int = 0,
    val selectedExecutionMode: ExecutionMode = ExecutionMode.FULL_GPU,
    val isTfliteModelLoaded: Boolean = false,
    val modelStatusMessage: String = "Đang kiểm tra file dcpt_nafnet_5d_fp32.tflite...",
    val degradedBitmap: Bitmap? = null,
    val groundTruthBitmap: Bitmap? = null,
    val restoredBitmap: Bitmap? = null,
    val restorationReport: RestorationReport? = null,
    val isBusy: Boolean = false,
    val progressText: String = "",
    val benchmarkResults: List<BenchmarkMetrics> = emptyList(),
    val yoloDetectSummary: YoloEvaluationSummary? = null,
    val yoloSegSummary: YoloEvaluationSummary? = null,
    val yoloBeforeVisualBitmap: Bitmap? = null,
    val yoloAfterVisualBitmap: Bitmap? = null
)

class MainViewModel(application: Application) : AndroidViewModel(application) {

    private val engine = DcptNafNetEngine(application.applicationContext)
    private val yoloEvaluator = YoloEvaluator(application.applicationContext)

    private val _uiState = MutableStateFlow(AppUiState())
    val uiState: StateFlow<AppUiState> = _uiState.asStateFlow()

    init {
        selectDegradation(DegradationType.DENOISE)
        refreshModelStatus()
        seedSampleImagesToDeviceGalleryIfNeeded()
    }

    /**
     * Tự động lưu sẵn 5 bộ ảnh suy thoái mẫu vào thư viện ảnh (Pictures & Downloads) của máy ảo / điện thoại
     * ngay lần chạy đầu tiên để người dùng bấm "Chọn ảnh từ máy" là thấy ảnh ngay trong Recent / Downloads / Images!
     */
    private fun seedSampleImagesToDeviceGalleryIfNeeded() {
        val context = getApplication<Application>().applicationContext
        viewModelScope.launch(Dispatchers.IO) {
            try {
                val resolver = context.contentResolver
                for (deg in DegradationType.entries) {
                    val samples = SampleTestImageProvider.loadSamplesForDegradation(context, deg)
                    val first = samples.firstOrNull() ?: continue
                    val fileName = "DCPT_${deg.id}_sample_lq.png"

                    // 1. Ghi vào MediaStore.Images (Pictures) để hiện trong tab Images & Recent
                    val imgValues = ContentValues().apply {
                        put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                        put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                        put(MediaStore.Images.Media.RELATIVE_PATH, Environment.DIRECTORY_PICTURES)
                        put(MediaStore.Images.Media.IS_PENDING, 1)
                    }
                    resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, imgValues)?.let { uri ->
                        resolver.openOutputStream(uri)?.use { out ->
                            first.degradedBitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                        }
                        imgValues.clear()
                        imgValues.put(MediaStore.Images.Media.IS_PENDING, 0)
                        resolver.update(uri, imgValues, null, null)
                    }

                    // 2. Ghi vào MediaStore.Downloads để hiện ngay trong mục Downloads
                    val dlValues = ContentValues().apply {
                        put(MediaStore.Downloads.DISPLAY_NAME, fileName)
                        put(MediaStore.Downloads.MIME_TYPE, "image/png")
                        put(MediaStore.Downloads.RELATIVE_PATH, Environment.DIRECTORY_DOWNLOADS)
                        put(MediaStore.Downloads.IS_PENDING, 1)
                    }
                    resolver.insert(MediaStore.Downloads.EXTERNAL_CONTENT_URI, dlValues)?.let { uri ->
                        resolver.openOutputStream(uri)?.use { out ->
                            first.degradedBitmap.compress(Bitmap.CompressFormat.PNG, 100, out)
                        }
                        dlValues.clear()
                        dlValues.put(MediaStore.Downloads.IS_PENDING, 0)
                        resolver.update(uri, dlValues, null, null)
                    }
                }
            } catch (_: Exception) {
            }
        }
    }

    private fun refreshModelStatus() {
        val loaded = engine.isModelAvailable()
        val msg = if (loaded) {
            "Đã sẵn sàng: dcpt_nafnet_5d_fp32.tflite (Input 256×256 FP32)"
        } else {
            "Chưa có dcpt_nafnet_5d_fp32.tflite trong assets/ (Bạn có thể bấm 'Nạp file .tflite' hoặc dùng chế độ mô phỏng sẵn có)"
        }
        _uiState.update { it.copy(isTfliteModelLoaded = loaded, modelStatusMessage = msg) }
    }

    fun selectDegradation(type: DegradationType) {
        val context = getApplication<Application>().applicationContext
        val samples = SampleTestImageProvider.loadSamplesForDegradation(context, type)
        val first = samples.firstOrNull()
        _uiState.update {
            it.copy(
                selectedDegradation = type,
                sampleList = samples,
                selectedSampleIndex = 0,
                degradedBitmap = first?.degradedBitmap,
                groundTruthBitmap = first?.groundTruthBitmap,
                restoredBitmap = null,
                restorationReport = null,
                yoloDetectSummary = null,
                yoloSegSummary = null,
                yoloBeforeVisualBitmap = null,
                yoloAfterVisualBitmap = null
            )
        }
    }

    fun selectSampleIndex(index: Int) {
        val samples = _uiState.value.sampleList
        if (index !in samples.indices) return
        val item = samples[index]
        _uiState.update {
            it.copy(
                selectedSampleIndex = index,
                degradedBitmap = item.degradedBitmap,
                groundTruthBitmap = item.groundTruthBitmap,
                restoredBitmap = null,
                restorationReport = null,
                yoloDetectSummary = null,
                yoloSegSummary = null,
                yoloBeforeVisualBitmap = null,
                yoloAfterVisualBitmap = null
            )
        }
    }

    fun selectExecutionMode(mode: ExecutionMode) {
        _uiState.update { it.copy(selectedExecutionMode = mode) }
    }

    /**
     * Cho phép chọn một ảnh bất kỳ từ thư viện ảnh của điện thoại.
     */
    fun loadCustomImageFromUri(uri: Uri) {
        val context = getApplication<Application>().applicationContext
        viewModelScope.launch(Dispatchers.IO) {
            val bmp = context.contentResolver.openInputStream(uri)?.use {
                BitmapFactory.decodeStream(it)
            } ?: return@launch

            _uiState.update {
                it.copy(
                    degradedBitmap = bmp,
                    groundTruthBitmap = bmp,
                    restoredBitmap = null,
                    restorationReport = null,
                    yoloDetectSummary = null,
                    yoloSegSummary = null,
                    yoloBeforeVisualBitmap = null,
                    yoloAfterVisualBitmap = null
                )
            }
        }
    }

    /**
     * Cho phép chọn file `dcpt_nafnet_5d_fp32.tflite` từ bộ nhớ điện thoại.
     */
    fun importTfliteModelFromUri(uri: Uri) {
        viewModelScope.launch(Dispatchers.IO) {
            _uiState.update {
                it.copy(isBusy = true, progressText = "Đang chép file mô hình .tflite vào bộ nhớ ứng dụng...")
            }
            try {
                val saved = engine.setCustomModelUri(uri)
                val sizeMb = saved.length() / (1024 * 1024)
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        isTfliteModelLoaded = true,
                        modelStatusMessage = "Đã nạp mô hình: ${saved.name} (${sizeMb} MB)",
                        progressText = ""
                    )
                }
            } catch (e: Exception) {
                _uiState.update {
                    it.copy(
                        isBusy = false,
                        modelStatusMessage = "Lỗi nạp file .tflite: ${e.message}",
                        progressText = ""
                    )
                }
            }
        }
    }

    /**
     * Thực hiện khôi phục ảnh hiện tại bằng cách:
     * 1) Khởi tạo DCPT-NAFNet theo chế độ GPU / GPU+CPU / CPU đã chọn.
     * 2) Chia ảnh thành các mảnh 256x256 (nếu kích thước khác 256x256).
     * 3) Khôi phục từng mảnh 256x256 rồi ghép lại đúng kích thước ban đầu.
     * 4) Tính PSNR trước & sau khôi phục.
     */
    fun restoreCurrentImage() {
        val currentDegraded = _uiState.value.degradedBitmap ?: return
        val currentGt = _uiState.value.groundTruthBitmap
        val degradationType = _uiState.value.selectedDegradation
        val mode = _uiState.value.selectedExecutionMode

        viewModelScope.launch(Dispatchers.Default) {
            _uiState.update {
                it.copy(
                    isBusy = true,
                    progressText = "Đang khởi tạo mô hình ở chế độ: ${mode.title}..."
                )
            }

            engine.initialize(mode)

            val tiledResult = ImageTilingProcessor.processFullImage(
                inputBitmap = currentDegraded,
                tileSize = 256,
                overlap = 16,
                onProgress = { done, total ->
                    _uiState.update {
                        it.copy(
                            progressText = "Đang khôi phục mảnh 256×256: $done / $total (${mode.title})"
                        )
                    }
                },
                tileInference = { tileFloat ->
                    engine.restoreTile256(tileFloat, degradationType)
                }
            )

            val psnrBefore = currentGt?.let { ImageTilingProcessor.calculatePsnr(currentDegraded, it) }
            val psnrAfter = currentGt?.let { ImageTilingProcessor.calculatePsnr(tiledResult.restoredBitmap, it) }

            val report = RestorationReport(
                degradationType = degradationType,
                originalWidth = currentDegraded.width,
                originalHeight = currentDegraded.height,
                tileCount = tiledResult.tileCount,
                totalRestoreTimeMs = tiledResult.totalInferenceMs,
                meanPerTileMs = tiledResult.totalInferenceMs / tiledResult.tileCount.coerceAtLeast(1),
                psnrBeforeDb = psnrBefore,
                psnrAfterDb = psnrAfter
            )

            _uiState.update {
                it.copy(
                    isBusy = false,
                    progressText = "",
                    restoredBitmap = tiledResult.restoredBitmap,
                    restorationReport = report
                )
            }
        }
    }

    /**
     * Chạy Benchmark cả 3 tình huống:
     * - Toàn bộ GPU
     * - Một phần GPU + Một phần CPU
     * - Toàn bộ CPU
     * Với mỗi tình huống: Warm-up 5 lần -> Chạy 50 lần lấy trung bình -> In ngay lên màn hình App.
     */
    fun runFullBenchmark5Warmup50Runs() {
        viewModelScope.launch(Dispatchers.Default) {
            _uiState.update {
                it.copy(
                    isBusy = true,
                    progressText = "Bắt đầu đo Benchmark (Warm-up 5 lần + Chạy 50 lần)..."
                )
            }

            val metrics = engine.runBenchmarkSuite(
                warmupRuns = 5,
                timedRuns = 50,
                onProgress = { mode, cur, total ->
                    _uiState.update {
                        it.copy(
                            progressText = "${mode.title}: lần chạy $cur / $total (5 warm-up + 50 đo)"
                        )
                    }
                }
            )

            _uiState.update {
                it.copy(
                    isBusy = false,
                    progressText = "",
                    benchmarkResults = metrics
                )
            }
        }
    }

    /**
     * Chạy đánh giá độc lập bằng YOLO:
     * - Thao tác 1: Segmentation ảnh test (`isSegmentation = true`)
     * - Thao tác 2: Object Detection trong ảnh test (`isSegmentation = false`)
     * So sánh chỉ số mAP@0.5 giữa ảnh suy thoái và ảnh vừa khôi phục.
     */
    fun runYoloEvaluation(isSegmentation: Boolean) {
        val degraded = _uiState.value.degradedBitmap ?: return
        val gt = _uiState.value.groundTruthBitmap ?: degraded

        viewModelScope.launch(Dispatchers.Default) {
            var restored = _uiState.value.restoredBitmap
            if (restored == null) {
                _uiState.update {
                    it.copy(
                        isBusy = true,
                        progressText = "Đang khôi phục ảnh trước khi đánh giá YOLO..."
                    )
                }
                engine.initialize(_uiState.value.selectedExecutionMode)
                val tiled = ImageTilingProcessor.processFullImage(
                    inputBitmap = degraded,
                    tileSize = 256,
                    overlap = 16
                ) { tile ->
                    engine.restoreTile256(tile, _uiState.value.selectedDegradation)
                }
                restored = tiled.restoredBitmap
                _uiState.update { it.copy(restoredBitmap = restored) }
            }

            val taskLabel = if (isSegmentation) "YOLO Segmentation" else "YOLO Object Detection"
            _uiState.update {
                it.copy(isBusy = true, progressText = "Đang chạy $taskLabel & tính chỉ số mAP@0.5...")
            }

            val summary = yoloEvaluator.evaluateBeforeAndAfter(
                gtBitmap = gt,
                degradedBitmap = degraded,
                restoredBitmap = restored!!,
                isSegmentation = isSegmentation
            )

            val beforeVis = yoloEvaluator.drawDetections(
                source = degraded,
                detections = summary.degradedDetections,
                drawSegmentationMask = isSegmentation
            )
            val afterVis = yoloEvaluator.drawDetections(
                source = restored,
                detections = summary.restoredDetections,
                drawSegmentationMask = isSegmentation
            )

            _uiState.update {
                it.copy(
                    isBusy = false,
                    progressText = "",
                    yoloDetectSummary = if (!isSegmentation) summary else it.yoloDetectSummary,
                    yoloSegSummary = if (isSegmentation) summary else it.yoloSegSummary,
                    yoloBeforeVisualBitmap = beforeVis,
                    yoloAfterVisualBitmap = afterVis
                )
            }
        }
    }

    override fun onCleared() {
        super.onCleared()
        engine.close()
    }
}

