package com.aioir.dcptnafnet

import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.viewmodel.compose.viewModel
import com.aioir.dcptnafnet.model.BenchmarkMetrics
import com.aioir.dcptnafnet.model.DegradationType
import com.aioir.dcptnafnet.model.ExecutionMode
import com.aioir.dcptnafnet.model.YoloEvaluationSummary
import com.aioir.dcptnafnet.ui.AppUiState
import com.aioir.dcptnafnet.ui.MainViewModel
import java.util.Locale

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = Color(0xFFF8FAFC)
                ) {
                    DcptRestorationApp()
                }
            }
        }
    }
}

@Composable
fun DcptRestorationApp(vm: MainViewModel = viewModel()) {
    val state by vm.uiState.collectAsState()
    var selectedTab by remember { mutableIntStateOf(0) }

    val imagePickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetContent()
    ) { uri: Uri? ->
        uri?.let { vm.loadCustomImageFromUri(it) }
    }

    val modelPickerLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.OpenDocument()
    ) { uri: Uri? ->
        uri?.let { vm.importTfliteModelFromUri(it) }
    }

    Scaffold(
        topBar = {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(Color(0xFF0F172A))
                    .padding(horizontal = 16.dp, vertical = 12.dp)
            ) {
                Text(
                    text = "DCPT-NAFNet (ICLR'25) — Khôi phục ảnh 5D",
                    color = Color.White,
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold
                )
                Text(
                    text = state.modelStatusMessage,
                    color = if (state.isTfliteModelLoaded) Color(0xFF4ADE80) else Color(0xFFFBBF24),
                    fontSize = 12.sp
                )
            }
        }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding)
        ) {
            TabRow(selectedTabIndex = selectedTab) {
                Tab(
                    selected = selectedTab == 0,
                    onClick = { selectedTab = 0 },
                    text = { Text("1. Khôi phục 5D (256×256)") }
                )
                Tab(
                    selected = selectedTab == 1,
                    onClick = { selectedTab = 1 },
                    text = { Text("2. Benchmark GPU/CPU") }
                )
                Tab(
                    selected = selectedTab == 2,
                    onClick = { selectedTab = 2 },
                    text = { Text("3. Đánh giá YOLO mAP") }
                )
            }

            if (state.isBusy) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(Color(0xFFE0F2FE))
                        .padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    CircularProgressIndicator(modifier = Modifier.height(22.dp).width(22.dp))
                    Spacer(modifier = Modifier.width(12.dp))
                    Text(
                        text = state.progressText,
                        color = Color(0xFF0369A1),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Medium
                    )
                }
            }

            when (selectedTab) {
                0 -> RestorationTabContent(
                    state = state,
                    onSelectDegradation = vm::selectDegradation,
                    onSelectSample = vm::selectSampleIndex,
                    onPickCustomImage = { imagePickerLauncher.launch("image/*") },
                    onImportTfliteModel = { modelPickerLauncher.launch(arrayOf("*/*")) },
                    onRunRestore = vm::restoreCurrentImage
                )

                1 -> BenchmarkTabContent(
                    state = state,
                    onSelectMode = vm::selectExecutionMode,
                    onRunBenchmark = vm::runFullBenchmark5Warmup50Runs
                )

                2 -> YoloEvaluationTabContent(
                    state = state,
                    onRunDetection = { vm.runYoloEvaluation(isSegmentation = false) },
                    onRunSegmentation = { vm.runYoloEvaluation(isSegmentation = true) }
                )
            }
        }
    }
}

@Composable
private fun RestorationTabContent(
    state: AppUiState,
    onSelectDegradation: (DegradationType) -> Unit,
    onSelectSample: (Int) -> Unit,
    onPickCustomImage: () -> Unit,
    onImportTfliteModel: () -> Unit,
    onRunRestore: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Card(
            colors = CardDefaults.cardColors(containerColor = Color.White),
            elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text(
                    text = "Chọn 1 trong 5 loại suy thoái (5D All-in-One):",
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
                Spacer(modifier = Modifier.height(6.dp))
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    DegradationType.entries.forEach { deg ->
                        FilterChip(
                            selected = state.selectedDegradation == deg,
                            onClick = { onSelectDegradation(deg) },
                            label = { Text(deg.displayName) }
                        )
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))
                Text(
                    text = "Chọn ảnh test (tự động chia thành các mảnh 256×256 rồi ghép lại):",
                    fontWeight = FontWeight.SemiBold,
                    fontSize = 13.sp
                )
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    state.sampleList.forEachIndexed { idx, sample ->
                        FilterChip(
                            selected = state.selectedSampleIndex == idx,
                            onClick = { onSelectSample(idx) },
                            label = { Text(sample.title) }
                        )
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedButton(onClick = onPickCustomImage, modifier = Modifier.weight(1f)) {
                        Text("Chọn ảnh từ máy", fontSize = 12.sp)
                    }
                    OutlinedButton(onClick = onImportTfliteModel, modifier = Modifier.weight(1f)) {
                        Text("Nạp file .tflite", fontSize = 12.sp)
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))
                Button(
                    onClick = onRunRestore,
                    enabled = !state.isBusy,
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF2563EB))
                ) {
                    Text(
                        text = "Khôi phục ảnh (Chia mảnh 256×256 & Ghép lại)",
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        // Hiển thị ảnh Trước và Sau khôi phục
        Card(
            colors = CardDefaults.cardColors(containerColor = Color.White),
            elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text(
                    text = "So sánh trực quan (Trước & Sau khi khôi phục):",
                    fontWeight = FontWeight.Bold,
                    fontSize = 14.sp
                )
                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Column(
                        modifier = Modifier.weight(1f),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Text("Ảnh suy thoái (Input)", fontSize = 12.sp, fontWeight = FontWeight.Medium)
                        Spacer(modifier = Modifier.height(4.dp))
                        state.degradedBitmap?.let { bmp ->
                            Image(
                                bitmap = bmp.asImageBitmap(),
                                contentDescription = "Degraded Image",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(180.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .border(1.dp, Color.LightGray, RoundedCornerShape(8.dp)),
                                contentScale = ContentScale.Fit
                            )
                            Text(
                                text = "Kích cỡ: ${bmp.width}×${bmp.height} px",
                                fontSize = 11.sp,
                                color = Color.Gray
                            )
                        }
                    }

                    Column(
                        modifier = Modifier.weight(1f),
                        horizontalAlignment = Alignment.CenterHorizontally
                    ) {
                        Text("Ảnh đã khôi phục (Output)", fontSize = 12.sp, fontWeight = FontWeight.Medium)
                        Spacer(modifier = Modifier.height(4.dp))
                        val outBmp = state.restoredBitmap
                        if (outBmp != null) {
                            Image(
                                bitmap = outBmp.asImageBitmap(),
                                contentDescription = "Restored Image",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(180.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .border(1.dp, Color(0xFF22C55E), RoundedCornerShape(8.dp)),
                                contentScale = ContentScale.Fit
                            )
                            Text(
                                text = "Kích cỡ ghép lại: ${outBmp.width}×${outBmp.height} px",
                                fontSize = 11.sp,
                                color = Color(0xFF15803D)
                            )
                        } else {
                            Box(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(180.dp)
                                    .clip(RoundedCornerShape(8.dp))
                                    .background(Color(0xFFF1F5F9)),
                                contentAlignment = Alignment.Center
                            ) {
                                Text("Bấm 'Khôi phục ảnh'", fontSize = 12.sp, color = Color.Gray)
                            }
                        }
                    }
                }

                state.restorationReport?.let { rep ->
                    Spacer(modifier = Modifier.height(10.dp))
                    HorizontalDivider()
                    Spacer(modifier = Modifier.height(8.dp))
                    Text(
                        text = "Thông số kỹ thuật khôi phục ảnh:",
                        fontWeight = FontWeight.Bold,
                        fontSize = 13.sp
                    )
                    Text(
                        text = "• Kích thước ảnh gốc & sau ghép: ${rep.originalWidth} × ${rep.originalHeight} px",
                        fontSize = 13.sp
                    )
                    Text(
                        text = "• Số mảnh 256×256 đã chia: ${rep.tileCount} mảnh",
                        fontSize = 13.sp
                    )
                    Text(
                        text = String.format(
                            Locale.US,
                            "• Thời gian suy luận: %.1f ms tổng (%.1f ms / mảnh 256×256)",
                            rep.totalRestoreTimeMs,
                            rep.meanPerTileMs
                        ),
                        fontSize = 13.sp
                    )
                    if (rep.psnrBeforeDb != null && rep.psnrAfterDb != null) {
                        Text(
                            text = String.format(
                                Locale.US,
                                "• Chỉ số PSNR: Trước = %.2f dB  ➔  Sau khôi phục = %.2f dB",
                                rep.psnrBeforeDb,
                                rep.psnrAfterDb
                            ),
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = Color(0xFF15803D)
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun BenchmarkTabContent(
    state: AppUiState,
    onSelectMode: (ExecutionMode) -> Unit,
    onRunBenchmark: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Card(
            colors = CardDefaults.cardColors(containerColor = Color.White),
            elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text(
                    text = "Kiểm tra 3 tình huống phần cứng (GPU / GPU+CPU / CPU)",
                    fontWeight = FontWeight.Bold,
                    fontSize = 15.sp
                )
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "Quy trình đúng yêu cầu của thầy: Với mỗi tình huống, chạy Warm-up 5 lần rồi chạy chính thức 50 lần trên mảnh 256×256 để lấy thời gian trung bình và in ngay trên App.",
                    fontSize = 12.sp,
                    color = Color.DarkGray
                )
                Spacer(modifier = Modifier.height(8.dp))

                ExecutionMode.entries.forEach { mode ->
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { onSelectMode(mode) }
                            .padding(vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        RadioButton(
                            selected = state.selectedExecutionMode == mode,
                            onClick = { onSelectMode(mode) }
                        )
                        Column {
                            Text(mode.title, fontWeight = FontWeight.SemiBold, fontSize = 13.sp)
                            Text(mode.description, fontSize = 11.sp, color = Color.Gray)
                        }
                    }
                }

                Spacer(modifier = Modifier.height(8.dp))
                Button(
                    onClick = onRunBenchmark,
                    enabled = !state.isBusy,
                    modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF0F766E))
                ) {
                    Text(
                        text = "Chạy Benchmark cả 3 tình huống (Warm-up 5 + Đo 50 lần)",
                        fontWeight = FontWeight.Bold
                    )
                }
            }
        }

        if (state.benchmarkResults.isNotEmpty()) {
            state.benchmarkResults.forEach { metric ->
                BenchmarkResultCard(metric)
            }
        }
    }
}

@Composable
private fun BenchmarkResultCard(metric: BenchmarkMetrics) {
    Card(
        colors = CardDefaults.cardColors(containerColor = Color.White),
        elevation = CardDefaults.cardElevation(defaultElevation = 2.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Text(
                text = metric.mode.title,
                fontWeight = FontWeight.Bold,
                fontSize = 14.sp,
                color = if (metric.supported) Color(0xFF0F172A) else Color(0xFFB91C1C)
            )
            Spacer(modifier = Modifier.height(4.dp))
            if (metric.supported) {
                Text(
                    text = String.format(
                        Locale.US,
                        "• Thời gian trung bình (50 lần sau 5 lần warm-up): %.2f ms / mảnh 256×256",
                        metric.meanLatencyMs
                    ),
                    fontWeight = FontWeight.Bold,
                    color = Color(0xFF0369A1),
                    fontSize = 13.sp
                )
                Text(
                    text = String.format(
                        Locale.US,
                        "• Nhanh nhất (Min): %.2f ms  |  Chậm nhất (Max): %.2f ms  |  Độ lệch chuẩn (Std): ±%.2f ms",
                        metric.minLatencyMs,
                        metric.maxLatencyMs,
                        metric.stdLatencyMs
                    ),
                    fontSize = 12.sp
                )
            }
            Text(
                text = "• Ghi chú: ${metric.statusNote}",
                fontSize = 11.sp,
                color = Color.Gray
            )
        }
    }
}

@Composable
private fun YoloEvaluationTabContent(
    state: AppUiState,
    onRunDetection: () -> Unit,
    onRunSegmentation: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(14.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Card(
            colors = CardDefaults.cardColors(containerColor = Color.White),
            elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
        ) {
            Column(modifier = Modifier.padding(12.dp)) {
                Text(
                    text = "Đánh giá ảnh test bằng YOLO qua 2 thao tác độc lập",
                    fontWeight = FontWeight.Bold,
                    fontSize = 15.sp
                )
                Spacer(modifier = Modifier.height(4.dp))
                Text(
                    text = "Đo chỉ số mAP@0.5 trên ảnh suy thoái (Trước khôi phục) so với ảnh đã khôi phục (Sau khôi phục) để kiểm chứng mức độ cải thiện:",
                    fontSize = 12.sp,
                    color = Color.DarkGray
                )
                Spacer(modifier = Modifier.height(10.dp))

                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    Button(
                        onClick = onRunDetection,
                        enabled = !state.isBusy,
                        modifier = Modifier.weight(1f),
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF4F46E5))
                    ) {
                        Text("1. YOLO Object Detection", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                    Button(
                        onClick = onRunSegmentation,
                        enabled = !state.isBusy,
                        modifier = Modifier.weight(1f),
                        colors = ButtonDefaults.buttonColors(containerColor = Color(0xFF9333EA))
                    ) {
                        Text("2. YOLO Segmentation", fontSize = 12.sp, fontWeight = FontWeight.Bold)
                    }
                }
            }
        }

        if (state.yoloBeforeVisualBitmap != null && state.yoloAfterVisualBitmap != null) {
            Card(
                colors = CardDefaults.cardColors(containerColor = Color.White),
                elevation = CardDefaults.cardElevation(defaultElevation = 2.dp)
            ) {
                Column(modifier = Modifier.padding(12.dp)) {
                    Text(
                        text = "Kết quả nhận diện trực quan trên ảnh test:",
                        fontWeight = FontWeight.Bold,
                        fontSize = 14.sp
                    )
                    Spacer(modifier = Modifier.height(8.dp))
                    Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Column(
                            modifier = Modifier.weight(1f),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text("YOLO trên ảnh suy thoái", fontSize = 12.sp, fontWeight = FontWeight.Medium)
                            Image(
                                bitmap = state.yoloBeforeVisualBitmap.asImageBitmap(),
                                contentDescription = "YOLO Before",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(175.dp)
                                    .clip(RoundedCornerShape(8.dp)),
                                contentScale = ContentScale.Fit
                            )
                        }
                        Column(
                            modifier = Modifier.weight(1f),
                            horizontalAlignment = Alignment.CenterHorizontally
                        ) {
                            Text("YOLO trên ảnh khôi phục", fontSize = 12.sp, fontWeight = FontWeight.Medium)
                            Image(
                                bitmap = state.yoloAfterVisualBitmap.asImageBitmap(),
                                contentDescription = "YOLO After",
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(175.dp)
                                    .clip(RoundedCornerShape(8.dp)),
                                contentScale = ContentScale.Fit
                            )
                        }
                    }
                }
            }
        }

        state.yoloDetectSummary?.let { YoloSummaryCard(it) }
        state.yoloSegSummary?.let { YoloSummaryCard(it) }
    }
}

@Composable
private fun YoloSummaryCard(summary: YoloEvaluationSummary) {
    val deltaMap = (summary.map50After - summary.map50Before) * 100.0
    Card(
        colors = CardDefaults.cardColors(containerColor = Color.White),
        elevation = CardDefaults.cardElevation(defaultElevation = 2.dp),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(modifier = Modifier.padding(12.dp)) {
            Text(
                text = summary.taskName,
                fontWeight = FontWeight.Bold,
                fontSize = 14.sp,
                color = Color(0xFF1E293B)
            )
            Spacer(modifier = Modifier.height(4.dp))
            Text(
                text = String.format(
                    Locale.US,
                    "• Chỉ số mAP@0.5: Trước khôi phục = %.1f%%  ➔  Sau khôi phục = %.1f%% (%+.1f%%)",
                    summary.map50Before * 100.0,
                    summary.map50After * 100.0,
                    deltaMap
                ),
                fontWeight = FontWeight.Bold,
                fontSize = 13.sp,
                color = if (deltaMap >= 0) Color(0xFF15803D) else Color(0xFFB91C1C)
            )
            Text(
                text = "• Số đối tượng khớp Ground Truth (IoU ≥ 0.5): Trước = ${summary.degradedMatchedCount}/${summary.gtObjectCount}  |  Sau = ${summary.restoredMatchedCount}/${summary.gtObjectCount}",
                fontSize = 12.sp
            )
            Text(
                text = String.format(
                    Locale.US,
                    "• Độ tự tin trung bình (Mean Confidence): Trước = %.1f%%  ➔  Sau = %.1f%%",
                    summary.meanConfBefore * 100.0,
                    summary.meanConfAfter * 100.0
                ),
                fontSize = 12.sp
            )
        }
    }
}

