import 'dart:io';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class TFLiteService {
  // Note: Interpreter.fromAsset expects the asset file name as declared
  // in pubspec (without the 'assets/' prefix) in many setups.
  static const String modelPath = 'cifar10_model.tflite';
  static const String labelsPath = 'assets/labels.txt';
  
  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _loaded = false;

  Future<bool> loadModel() async {
    print('[TFLiteService] loadModel: start');
    try {
      print('[TFLiteService] loading interpreter from asset: $modelPath');
      // add a timeout so we don't hang forever
      _interpreter = await Interpreter.fromAsset(modelPath).timeout(
        Duration(seconds: 20),
        onTimeout: () {
          throw Exception('Interpreter.fromAsset timed out');
        },
      );
      print('[TFLiteService] interpreter loaded');

      // Load labels
      print('[TFLiteService] loading labels from: $labelsPath');
      String labelsData = await rootBundle.loadString(labelsPath).timeout(
        Duration(seconds: 5),
        onTimeout: () => '',
      );
      _labels = labelsData.split('\n').where((label) => label.isNotEmpty).toList();
      if (_labels.isEmpty) {
        print('[TFLiteService] labels file empty or missing, using defaults');
        _labels = ['airplane','automobile','bird','cat','deer',
                  'dog','frog','horse','ship','truck'];
      } else {
        print('[TFLiteService] loaded ${_labels.length} labels');
      }

      _loaded = true;
      print('[TFLiteService] loadModel: done (ready)');
      return true;
    } catch (e, st) {
      print('[TFLiteService] Error loading model: $e');
      print(st);
      _loaded = false;
      return false;
    }
  }

  bool get isReady => _loaded && _interpreter != null;

  Future<Map<String, dynamic>> classifyImage(File imageFile) async {
    if (_interpreter == null) {
      throw Exception('TFLite interpreter not initialized');
    }

    // Read and preprocess the image
    img.Image? image = img.decodeImage(await imageFile.readAsBytes());
    if (image == null) throw Exception('Failed to load image');
    
    // Resize to 32x32 (CIFAR-10 format)
    image = img.copyResize(image, width: 32, height: 32);
    
    // Convert to float32 array and normalize to [0,1]
    var input = List.generate(
      1,
      (index) => List.generate(
        32,
        (y) => List.generate(
          32,
          (x) => List.generate(
            3,
            (c) {
              int pixel = image!.getPixel(x, y);
              return c == 0
                  ? img.getRed(pixel) / 255.0
                  : c == 1
                      ? img.getGreen(pixel) / 255.0
                      : img.getBlue(pixel) / 255.0;
            },
          ),
        ),
      ),
    );

    // Output tensor shape [1, num_classes]
    var output = List.filled(1 * _labels.length, 0.0).reshape([1, _labels.length]);

    // Run inference
    _interpreter!.run(input, output);

    // Get prediction
    var probs = output[0] as List<double>;
    int maxIndex = 0;
    double maxProb = probs[0];
    
    for (int i = 1; i < probs.length; i++) {
      if (probs[i] > maxProb) {
        maxProb = probs[i];
        maxIndex = i;
      }
    }

    return {
      'predicted_class': _labels[maxIndex],
      'confidence': maxProb,
      'probabilities': probs,
    };
  }

  void dispose() {
    _interpreter?.close();
  }
}