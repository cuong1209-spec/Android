# Giữ nguyên các lớp JNI của LiteRT (TensorFlow Lite) và GPU Delegate
-keep class org.tensorflow.lite.** { *; }
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn org.tensorflow.lite.**

