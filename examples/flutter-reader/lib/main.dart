import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'reader.dart';

void main() {
  runApp(const MaterialApp(home: VieDemo()));
}

class VieDemo extends StatefulWidget {
  const VieDemo({super.key});

  @override
  State<VieDemo> createState() => _VieDemoState();
}

class _VieDemoState extends State<VieDemo> {
  static const _native = MethodChannel('vie.demo/models');
  final _text = TextEditingController(text: 'Hello from Vie.');
  bool _busy = false;
  String _message = '';

  @override
  void initState() {
    super.initState();
    if (const bool.fromEnvironment('VIE_SMOKE')) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _generate());
    }
  }

  @override
  void dispose() {
    _text.dispose();
    super.dispose();
  }

  Future<void> _generate() async {
    final text = _text.text.trim();
    if (text.isEmpty) {
      setState(() => _message = 'Enter text to synthesize.');
      return;
    }
    setState(() {
      _busy = true;
      _message = 'Generating speech…';
    });
    String result;
    try {
      final paths = await _native.invokeMapMethod<String, String>('prepare');
      final models = paths?['models'];
      final output = paths?['output'];
      if (models == null || output == null) {
        throw StateError('Missing model or output path');
      }
      final seconds = await generateKokoro(models, text, output);
      result = 'Wrote ${seconds.toStringAsFixed(2)} s of audio to $output';
    } catch (error) {
      result = error.toString();
    }
    debugPrint(result);
    if (!mounted) return;
    setState(() {
      _busy = false;
      _message = result;
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Vie speech demo')),
      body: SafeArea(
        child: ListView(
          padding: const EdgeInsets.all(20),
          children: [
            TextField(
              controller: _text,
              minLines: 2,
              maxLines: 5,
              decoration: const InputDecoration(labelText: 'Text to speak'),
            ),
            const SizedBox(height: 16),
            FilledButton(
              onPressed: _busy ? null : _generate,
              child: const Text('Generate Kokoro WAV'),
            ),
            const SizedBox(height: 16),
            SelectableText(_message),
          ],
        ),
      ),
    );
  }
}
