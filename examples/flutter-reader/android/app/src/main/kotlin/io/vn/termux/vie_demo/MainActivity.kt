package io.vn.termux.vie_demo

import android.system.Os
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import io.flutter.plugin.common.StandardMethodCodec
import java.io.File

class MainActivity : FlutterActivity() {
    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        val messenger = flutterEngine.dartExecutor.binaryMessenger
        MethodChannel(
            messenger, "vie.demo/models", StandardMethodCodec.INSTANCE,
            messenger.makeBackgroundTaskQueue()
        ).setMethodCallHandler { call, result ->
            if (call.method != "prepare") {
                result.notImplemented()
                return@setMethodCallHandler
            }
            try {
                val runtime = File(applicationInfo.nativeLibraryDir, "libonnxruntime.so")
                Os.setenv("ORT_DYLIB_PATH", runtime.absolutePath, true)
                val models = File(filesDir, "models")
                for (path in listOf("kokoro/onnx/model.onnx", "kokoro/voices/af_heart.bin")) {
                    val output = File(models, path)
                    if (output.isFile) continue
                    output.parentFile?.mkdirs()
                    val pending = File.createTempFile("asset-", ".tmp", output.parentFile)
                    try {
                        assets.open("models/$path").use { input ->
                            pending.outputStream().use { input.copyTo(it) }
                        }
                        check(pending.renameTo(output)) { "Could not install $path" }
                    } finally {
                        pending.delete()
                    }
                }
                val output = File(cacheDir, "vie-demo.wav")
                result.success(mapOf("models" to models.absolutePath, "output" to output.absolutePath))
            } catch (error: Exception) {
                result.error("VIE_SETUP", error.message, null)
            }
        }
    }
}
