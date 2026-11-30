# Flutter reader example

Provide one Flutter app that synthesizes a Kokoro WAV through the existing Vie
reader ABI on Android and iOS. Android loads packaged shared libraries and
copies bundled model files to its private directory. iOS links the reader
archive and locates the bundled models in the app resources. Dart invokes the
reader from a worker isolate on both platforms.

Use the same model layout as the desktop examples. Keep downloads and native
libraries out of Git. The walkthrough covers app setup and how to copy a
generated WAV. CI launches both apps and verifies and publishes their actual
output.
