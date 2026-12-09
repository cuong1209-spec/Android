package com.aioir.dcptnafnet.core

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import com.aioir.dcptnafnet.model.DegradationType
import kotlin.math.exp
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.random.Random

/**
 * Quản lý các bộ ảnh test cho cả 5 loại suy thoái (Denoise, Derain, Dehaze, Deblur, Low-light):
 * - Nếu bạn đặt ảnh thật từ các tập test (CBSD68, Rain100L, SOTS, GoPro, LOL) vào
 *   `app/src/main/assets/test_samples/<degradation_id>/`, ứng dụng sẽ tự động đọc ra.
 * - Đồng thời ứng dụng cũng sinh sẵn 3 ảnh test kích thước 512x384 (lớn hơn 256x256 để kiểm tra
 *   tính năng chia mảnh 256x256 - Tiling) cho mỗi loại trong 5 loại suy thoái để bạn chạy thử ngay lập tức!
 */
object SampleTestImageProvider {

    data class TestSamplePair(
        val title: String,
        val degradedBitmap: Bitmap,
        val groundTruthBitmap: Bitmap
    )

    fun loadSamplesForDegradation(
        context: Context,
        type: DegradationType
    ): List<TestSamplePair> {
        val fromAssets = tryLoadFromAssets(context, type)
        if (fromAssets.isNotEmpty()) return fromAssets

        // Tạo 3 mẫu ảnh 512x384 (cần chia thành 4 mảnh 256x256 khi khôi phục)
        return (1..3).map { sceneIdx ->
            val gt = createCleanStreetScene(width = 512, height = 384, seed = sceneIdx * 17)
            val lq = applyDegradation(gt, type, seed = sceneIdx * 31)
            TestSamplePair(
                title = "${type.datasetName} - Mẫu #$sceneIdx (512×384)",
                degradedBitmap = lq,
                groundTruthBitmap = gt
            )
        }
    }

    private fun tryLoadFromAssets(
        context: Context,
        type: DegradationType
    ): List<TestSamplePair> {
        val folder = "test_samples/${type.id}"
        return try {
            val files = context.assets.list(folder)?.filter {
                it.endsWith("_lq.png") || it.endsWith("_lq.jpg")
            }.orEmpty()
            files.mapNotNull { lqName ->
                val gtName = lqName.replace("_lq.", "_gt.")
                val lqBmp = context.assets.open("$folder/$lqName").use {
                    BitmapFactory.decodeStream(it)
                } ?: return@mapNotNull null
                val gtBmp = try {
                    context.assets.open("$folder/$gtName").use {
                        BitmapFactory.decodeStream(it)
                    } ?: lqBmp
                } catch (_: Exception) {
                    lqBmp
                }
                TestSamplePair(
                    title = lqName.substringBeforeLast("."),
                    degradedBitmap = lqBmp,
                    groundTruthBitmap = gtBmp
                )
            }
        } catch (_: Exception) {
            emptyList()
        }
    }

    /**
     * Vẽ một khung cảnh đường phố chuẩn 512x384 gồm: nền trời, mặt đường, ô tô, biển báo Stop,
     * cột đèn giao thông và người đi bộ (để cả PSNR lẫn YOLO Detection/Segmentation đều đo đạc trực quan).
     */
    private fun createCleanStreetScene(width: Int, height: Int, seed: Int): Bitmap {
        val bmp = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG)

        // Bầu trời & mặt đường
        paint.color = Color.rgb(135, 195, 245)
        canvas.drawRect(0f, 0f, width.toFloat(), height * 0.55f, paint)
        paint.color = Color.rgb(75, 82, 92)
        canvas.drawRect(0f, height * 0.55f, width.toFloat(), height.toFloat(), paint)

        // Vạch kẻ đường
        paint.color = Color.rgb(245, 215, 70)
        for (i in 0..5) {
            val x = i * (width / 5.5f) + (seed % 15)
            canvas.drawRect(x, height * 0.74f, x + 42f, height * 0.77f, paint)
        }

        // Vùng 1: Đèn giao thông (Traffic Light) [0.18..0.34, 0.14..0.42]
        paint.color = Color.rgb(45, 50, 58)
        canvas.drawRoundRect(
            RectF(width * 0.21f, height * 0.15f, width * 0.30f, height * 0.41f),
            10f, 10f, paint
        )
        paint.color = Color.rgb(240, 60, 50)
        canvas.drawCircle(width * 0.255f, height * 0.20f, 11f, paint)
        paint.color = Color.rgb(250, 200, 40)
        canvas.drawCircle(width * 0.255f, height * 0.28f, 11f, paint)
        paint.color = Color.rgb(40, 210, 95)
        canvas.drawCircle(width * 0.255f, height * 0.36f, 11f, paint)

        // Vùng 2: Xe ô tô (Car) [0.12..0.46, 0.52..0.84]
        val carColors = intArrayOf(
            Color.rgb(220, 55, 50),
            Color.rgb(45, 125, 230),
            Color.rgb(35, 175, 105)
        )
        paint.color = carColors[seed % carColors.size]
        canvas.drawRoundRect(
            RectF(width * 0.13f, height * 0.60f, width * 0.45f, height * 0.79f),
            16f, 16f, paint
        )
        canvas.drawRoundRect(
            RectF(width * 0.18f, height * 0.52f, width * 0.39f, height * 0.63f),
            12f, 12f, paint
        )
        paint.color = Color.rgb(210, 235, 255)
        canvas.drawRect(width * 0.20f, height * 0.54f, width * 0.37f, height * 0.61f, paint)
        paint.color = Color.rgb(28, 30, 35)
        canvas.drawCircle(width * 0.20f, height * 0.79f, 20f, paint)
        canvas.drawCircle(width * 0.38f, height * 0.79f, 20f, paint)

        // Vùng 3: Người đi bộ (Person) [0.48..0.66, 0.42..0.85]
        paint.color = Color.rgb(245, 195, 155)
        canvas.drawCircle(width * 0.57f, height * 0.48f, 18f, paint)
        paint.color = Color.rgb(245, 140, 40)
        canvas.drawRoundRect(
            RectF(width * 0.52f, height * 0.53f, width * 0.62f, height * 0.72f),
            10f, 10f, paint
        )
        paint.color = Color.rgb(40, 75, 145)
        canvas.drawRect(width * 0.53f, height * 0.72f, width * 0.565f, height * 0.84f, paint)
        canvas.drawRect(width * 0.575f, height * 0.72f, width * 0.61f, height * 0.84f, paint)

        // Vùng 4: Biển báo (Stop Sign) [0.62..0.86, 0.16..0.48]
        paint.color = Color.rgb(215, 40, 40)
        canvas.drawCircle(width * 0.74f, height * 0.30f, 44f, paint)
        paint.color = Color.WHITE
        paint.style = Paint.Style.STROKE
        paint.strokeWidth = 5f
        canvas.drawCircle(width * 0.74f, height * 0.30f, 40f, paint)
        paint.style = Paint.Style.FILL
        paint.textSize = 24f
        paint.isFakeBoldText = true
        canvas.drawText("STOP", width * 0.685f, height * 0.32f, paint)

        return bmp
    }

    /**
     * Tạo suy thoái đúng bản chất vật lý của 5 bài toán trong Bảng 3:
     * 1. Denoise (Gaussian σ=25)
     * 2. Derain (Rain streaks)
     * 3. Dehaze (Atmospheric scattering)
     * 4. Deblur (Horizontal motion blur)
     * 5. Low-Light (Gamma darkening + sensor noise)
     */
    private fun applyDegradation(clean: Bitmap, type: DegradationType, seed: Int): Bitmap {
        val w = clean.width
        val h = clean.height
        val src = IntArray(w * h)
        clean.getPixels(src, 0, w, 0, 0, w, h)
        val dst = IntArray(w * h)
        val rng = Random(seed)

        when (type) {
            DegradationType.DENOISE -> {
                for (i in src.indices) {
                    val r = ((src[i] shr 16) and 0xFF) + rng.nextInt(-36, 37)
                    val g = ((src[i] shr 8) and 0xFF) + rng.nextInt(-36, 37)
                    val b = (src[i] and 0xFF) + rng.nextInt(-36, 37)
                    dst[i] = packRgb(r, g, b)
                }
            }

            DegradationType.DERAIN -> {
                src.copyInto(dst)
                repeat(380) {
                    val rx = rng.nextInt(0, w - 10)
                    val ry = rng.nextInt(0, h - 24)
                    val len = rng.nextInt(12, 22)
                    for (k in 0 until len) {
                        val y = min(h - 1, ry + k)
                        val x = min(w - 1, rx + k / 3)
                        val idx = y * w + x
                        val r = ((dst[idx] shr 16) and 0xFF) + 95
                        val g = ((dst[idx] shr 8) and 0xFF) + 100
                        val b = (dst[idx] and 0xFF) + 110
                        dst[idx] = packRgb(r, g, b)
                    }
                }
            }

            DegradationType.DEHAZE -> {
                for (y in 0 until h) {
                    val dy = (y - h / 2.0) / 210.0
                    for (x in 0 until w) {
                        val dx = (x - w / 2.0) / 210.0
                        val t = (0.42 + 0.22 * exp(-(dx * dx + dy * dy))).coerceIn(0.35, 0.75)
                        val c = src[y * w + x]
                        val r = (((c shr 16) and 0xFF) * t + 230 * (1.0 - t)).roundToInt()
                        val g = (((c shr 8) and 0xFF) * t + 235 * (1.0 - t)).roundToInt()
                        val b = ((c and 0xFF) * t + 242 * (1.0 - t)).roundToInt()
                        dst[y * w + x] = packRgb(r, g, b)
                    }
                }
            }

            DegradationType.DEBLUR -> {
                val radius = 5
                val kSize = 2 * radius + 1
                for (y in 0 until h) {
                    val row = y * w
                    for (x in 0 until w) {
                        var sr = 0
                        var sg = 0
                        var sb = 0
                        for (d in -radius..radius) {
                            val sx = (x + d).coerceIn(0, w - 1)
                            val c = src[row + sx]
                            sr += (c shr 16) and 0xFF
                            sg += (c shr 8) and 0xFF
                            sb += c and 0xFF
                        }
                        dst[row + x] = packRgb(sr / kSize, sg / kSize, sb / kSize)
                    }
                }
            }

            DegradationType.LOWLIGHT -> {
                for (i in src.indices) {
                    val r = (((src[i] shr 16) and 0xFF) / 255.0).pow(2.4) * 0.28 * 255.0
                    val g = (((src[i] shr 8) and 0xFF) / 255.0).pow(2.4) * 0.28 * 255.0
                    val b = ((src[i] and 0xFF) / 255.0).pow(2.4) * 0.28 * 255.0
                    dst[i] = packRgb(r.roundToInt(), g.roundToInt(), b.roundToInt())
                }
            }
        }

        val out = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        out.setPixels(dst, 0, w, 0, 0, w, h)
        return out
    }

    private fun packRgb(r: Int, g: Int, b: Int): Int {
        return (0xFF shl 24) or
            (r.coerceIn(0, 255) shl 16) or
            (g.coerceIn(0, 255) shl 8) or
            b.coerceIn(0, 255)
    }
}

