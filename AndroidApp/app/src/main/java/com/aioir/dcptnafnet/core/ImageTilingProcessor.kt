package com.aioir.dcptnafnet.core

import android.graphics.Bitmap
import kotlin.math.ceil
import kotlin.math.log10
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

object ImageTilingProcessor {

    const val TILE_SIZE = 256

    data class TiledResult(
        val restoredBitmap: Bitmap,
        val tileCount: Int,
        val totalInferenceMs: Double
    )
    fun bitmapTileToFloatArray(
        pixels: IntArray,
        imgWidth: Int,
        imgHeight: Int,
        startX: Int,
        startY: Int,
        tileSize: Int = TILE_SIZE,
        outBuffer: FloatArray = FloatArray(tileSize * tileSize * 3)
    ): FloatArray {
        var idx = 0
        for (dy in 0 until tileSize) {
            // Đệm gương (reflect padding) nếu tọa độ vượt quá kích thước ảnh gốc
            val y = reflectIndex(startY + dy, imgHeight)
            val rowOffset = y * imgWidth
            for (dx in 0 until tileSize) {
                val x = reflectIndex(startX + dx, imgWidth)
                val argb = pixels[rowOffset + x]
                val r = (argb shr 16) and 0xFF
                val g = (argb shr 8) and 0xFF
                val b = argb and 0xFF
                outBuffer[idx++] = r / 255.0f
                outBuffer[idx++] = g / 255.0f
                outBuffer[idx++] = b / 255.0f
            }
        }
        return outBuffer
    }

    private fun reflectIndex(coord: Int, length: Int): Int {
        if (length <= 1) return 0
        var c = coord
        if (c < 0) c = -c
        if (c >= length) {
            c = 2 * length - 2 - c
        }
        return c.coerceIn(0, length - 1)
    }

    fun processFullImage(
        inputBitmap: Bitmap,
        tileSize: Int = TILE_SIZE,
        overlap: Int = 16,
        onProgress: (completedTiles: Int, totalTiles: Int) -> Unit = { _, _ -> },
        tileInference: (FloatArray) -> FloatArray
    ): TiledResult {
        val width = inputBitmap.width
        val height = inputBitmap.height
        val stride = (tileSize - overlap).coerceAtLeast(1)

        val numCols = max(1, ceil((max(width, tileSize) - overlap).toDouble() / stride).toInt())
        val numRows = max(1, ceil((max(height, tileSize) - overlap).toDouble() / stride).toInt())
        val totalTiles = numRows * numCols

        val inPixels = IntArray(width * height)
        inputBitmap.getPixels(inPixels, 0, width, 0, 0, width, height)

        // Bộ đệm tích lũy R, G, B và trọng số cho từng pixel của ảnh đầu ra
        val sumR = FloatArray(width * height)
        val sumG = FloatArray(width * height)
        val sumB = FloatArray(width * height)
        val weightSum = FloatArray(width * height)

        val tileInput = FloatArray(tileSize * tileSize * 3)
        var completed = 0
        var totalInferenceNs = 0L

        for (row in 0 until numRows) {
            val startY = row * stride
            for (col in 0 until numCols) {
                val startX = col * stride

                bitmapTileToFloatArray(
                    pixels = inPixels,
                    imgWidth = width,
                    imgHeight = height,
                    startX = startX,
                    startY = startY,
                    tileSize = tileSize,
                    outBuffer = tileInput
                )

                val t0 = System.nanoTime()
                val restoredTile = tileInference(tileInput)
                totalInferenceNs += (System.nanoTime() - t0)

                // Ghép mảnh đã khôi phục về lại khung ảnh gốc (cắt bỏ phần đệm vượt quá width/height)
                val maxDy = min(tileSize, height - startY)
                val maxDx = min(tileSize, width - startX)
                for (dy in 0 until maxDy) {
                    val outY = startY + dy
                    val outRowOffset = outY * width
                    val tileRowOffset = dy * tileSize * 3
                    for (dx in 0 until maxDx) {
                        val outIdx = outRowOffset + (startX + dx)
                        val tileIdx = tileRowOffset + dx * 3
                        sumR[outIdx] += restoredTile[tileIdx]
                        sumG[outIdx] += restoredTile[tileIdx + 1]
                        sumB[outIdx] += restoredTile[tileIdx + 2]
                        weightSum[outIdx] += 1.0f
                    }
                }

                completed++
                onProgress(completed, totalTiles)
            }
        }

        val outPixels = IntArray(width * height)
        for (i in outPixels.indices) {
            val w = weightSum[i].coerceAtLeast(1e-6f)
            val r = ((sumR[i] / w).coerceIn(0.0f, 1.0f) * 255.0f).roundToInt().coerceIn(0, 255)
            val g = ((sumG[i] / w).coerceIn(0.0f, 1.0f) * 255.0f).roundToInt().coerceIn(0, 255)
            val b = ((sumB[i] / w).coerceIn(0.0f, 1.0f) * 255.0f).roundToInt().coerceIn(0, 255)
            outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }

        val outBitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        outBitmap.setPixels(outPixels, 0, width, 0, 0, width, height)

        return TiledResult(
            restoredBitmap = outBitmap,
            tileCount = totalTiles,
            totalInferenceMs = totalInferenceNs / 1_000_000.0
        )
    }


    fun calculatePsnr(bmp1: Bitmap, bmp2: Bitmap): Double {
        if (bmp1.width != bmp2.width || bmp1.height != bmp2.height) return 0.0
        val w = bmp1.width
        val h = bmp1.height
        val p1 = IntArray(w * h)
        val p2 = IntArray(w * h)
        bmp1.getPixels(p1, 0, w, 0, 0, w, h)
        bmp2.getPixels(p2, 0, w, 0, 0, w, h)

        var mseSum = 0.0
        for (i in p1.indices) {
            val r1 = (p1[i] shr 16) and 0xFF
            val g1 = (p1[i] shr 8) and 0xFF
            val b1 = p1[i] and 0xFF

            val r2 = (p2[i] shr 16) and 0xFF
            val g2 = (p2[i] shr 8) and 0xFF
            val b2 = p2[i] and 0xFF

            val dr = (r1 - r2).toDouble()
            val dg = (g1 - g2).toDouble()
            val db = (b1 - b2).toDouble()
            mseSum += (dr * dr + dg * dg + db * db) / 3.0
        }
        val mse = mseSum / p1.size
        if (mse < 1e-10) return 100.0
        return 10.0 * log10((255.0 * 255.0) / mse)
    }
}

