import Flutter
import UIKit

@main
@objc class AppDelegate: FlutterAppDelegate, FlutterImplicitEngineDelegate {
  private var modelsChannel: FlutterMethodChannel?

  func didInitializeImplicitFlutterEngine(_ engineBridge: FlutterImplicitEngineBridge) {
    GeneratedPluginRegistrant.register(with: engineBridge.pluginRegistry)
    let channel = FlutterMethodChannel(
      name: "vie.demo/models",
      binaryMessenger: engineBridge.applicationRegistrar.messenger()
    )
    channel.setMethodCallHandler { call, result in
      guard call.method == "prepare" else {
        result(FlutterMethodNotImplemented)
        return
      }
      guard let models = Bundle.main.url(forResource: "models", withExtension: nil) else {
        result(FlutterError(code: "VIE_SETUP", message: "Missing bundled models", details: nil))
        return
      }
      let output = FileManager.default.temporaryDirectory.appendingPathComponent("vie-demo.wav")
      result(["models": models.path, "output": output.path])
    }
    modelsChannel = channel
  }
}
