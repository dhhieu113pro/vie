import 'dart:ffi';
import 'dart:io';
import 'dart:isolate';

import 'package:ffi/ffi.dart';

typedef _Open = Pointer<Void> Function(Pointer<Utf8>, Pointer<Pointer<Utf8>>);
typedef _SynthesizeNative = Int Function(
  Pointer<Void>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Float,
  Pointer<Utf8>,
  Pointer<Double>,
  Pointer<Pointer<Utf8>>,
);
typedef _Synthesize = int Function(
  Pointer<Void>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  Pointer<Utf8>,
  double,
  Pointer<Utf8>,
  Pointer<Double>,
  Pointer<Pointer<Utf8>>,
);
typedef _ReleaseNative = Void Function(Pointer<Void>);
typedef _Release = void Function(Pointer<Void>);

/// Call from a worker isolate so model loading and inference leave the UI responsive.
Future<double> generateKokoro(String models, String text, String output) =>
    Isolate.run(() => _synthesizeKokoro(models, text, output));

double _synthesizeKokoro(String models, String text, String output) {
  final lib = Platform.isAndroid
      ? DynamicLibrary.open('libvieneu_ffi.so')
      : DynamicLibrary.process();
  final open = lib.lookupFunction<_Open, _Open>('vieneu_reader_open');
  final synthesize = lib.lookupFunction<_SynthesizeNative, _Synthesize>(
    'vieneu_reader_synthesize',
  );
  final close = lib.lookupFunction<_ReleaseNative, _Release>(
    'vieneu_reader_close',
  );
  final free = lib.lookupFunction<_ReleaseNative, _Release>('vieneu_free');

  return using((arena) {
    final error = arena<Pointer<Utf8>>();
    StateError failure(String operation) {
      final message = error.value;
      if (message == nullptr) return StateError('$operation failed');
      try {
        return StateError(message.toDartString());
      } finally {
        free(message.cast());
      }
    }

    final reader = open(models.toNativeUtf8(allocator: arena), error);
    if (reader == nullptr) throw failure('Opening Vie');
    try {
      final duration = arena<Double>();
      final status = synthesize(
        reader,
        'kokoro'.toNativeUtf8(allocator: arena),
        text.toNativeUtf8(allocator: arena),
        'af_heart'.toNativeUtf8(allocator: arena),
        nullptr,
        1,
        output.toNativeUtf8(allocator: arena),
        duration,
        error,
      );
      if (status != 0) throw failure('Synthesizing');
      return duration.value;
    } finally {
      close(reader);
    }
  });
}
