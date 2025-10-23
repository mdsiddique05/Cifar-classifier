// main.dart - Simple working Flutter app
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:http/http.dart' as http;
import 'dart:convert';
import 'dart:io';
import 'tflite_service.dart';

// *** Add your machine's local IP address here ***
// Windows: ipconfig, Mac/Linux: ifconfig or ip addr
const String API_URL = 'http://192.168.0.5:8000'; // <-- IMPORTANT: REPLACE WITH YOUR IP

void main() {
  runApp(MyApp());
}

class MyApp extends StatelessWidget {
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'CIFAR-10 Classifier',
      theme: ThemeData(
        primarySwatch: Colors.blue,
        useMaterial3: true,
      ),
      home: ImageClassifierScreen(),
    );
  }
}

class ImageClassifierScreen extends StatefulWidget {
  @override
  _ImageClassifierScreenState createState() => _ImageClassifierScreenState();
}

class _ImageClassifierScreenState extends State<ImageClassifierScreen> {
  final TFLiteService _tfliteService = TFLiteService();
  File? _image;
  String _result = 'Select an image to classify';
  bool _isLoading = false;
  final ImagePicker _picker = ImagePicker();
  bool _modelReady = false;

  @override
  void initState() {
    super.initState();
    _tfliteService.loadModel().then((ok) {
      if (mounted) {
        setState(() {
          _modelReady = ok;
          if (!ok) {
            _result = 'On-device model failed to load. API calls are still possible.';
          }
        });
      }
    });
  }

  @override
  void dispose() {
    _tfliteService.dispose();
    super.dispose();
  }

  Future<void> _pickImage(ImageSource source) async {
    try {
      final XFile? pickedFile = await _picker.pickImage(
        source: source,
        maxWidth: 300,
        maxHeight: 300,
        imageQuality: 80,
      );

      if (pickedFile != null) {
        setState(() {
          _image = File(pickedFile.path);
          _isLoading = true;
          _result = '🤖 Analyzing image...';
        });

        // *** SWITCH BETWEEN ON-DEVICE AND API CALL HERE ***

        // Option 1: Use the on-device TFLite model
        // await _classifyImage();

        // Option 2: Use the FastAPI backend (recommended for testing the full loop)
        await _classifyWithAPI(API_URL);

      }
    } catch (e) {
      setState(() {
        _result = 'Error picking image: $e';
        _isLoading = false;
      });
    }
  }

  // On-device classification method
  Future<void> _classifyImage() async {
    if (_image == null || !_modelReady) return;

    try {
      final result = await _tfliteService.classifyImage(_image!);
      setState(() {
        _result = '''
🎯 Prediction: ${result['predicted_class']}
🔥 Confidence: ${(result['confidence'] * 100).toStringAsFixed(1)}%

💡 Using on-device TFLite model!
      ''';
        _isLoading = false;
      });
    } catch (e) {
      setState(() {
        _result = 'Error classifying with on-device model: $e';
        _isLoading = false;
      });
    }
  }

  // --- MODIFIED METHOD ---
  // Real API call method that matches the new FastAPI response
  Future<void> _classifyWithAPI(String apiUrl) async {
    if (_image == null) return;

    setState(() {
      _isLoading = true;
    });

    try {
      var request = http.MultipartRequest('POST', Uri.parse('$apiUrl/predict'));
      request.files.add(await http.MultipartFile.fromPath('file', _image!.path));

      var response = await request.send();
      var responseData = await response.stream.bytesToString();

      if (response.statusCode == 200) {
        var jsonData = json.decode(responseData);

        // Extract data from the new JSON structure
        String prediction = jsonData['prediction'];
        List<dynamic> probabilities = jsonData['probabilities'];

        // Find the highest probability value
        double confidence = probabilities.reduce((curr, next) => curr > next ? curr : next);

        setState(() {
          _result = '''
🎯 Prediction: $prediction
🔥 Confidence: ${(confidence * 100).toStringAsFixed(1)}%

☁️ Result from FastAPI Server!
          ''';
        });
      } else {
        setState(() {
          _result = 'API Error: ${response.statusCode}\nResponse: $responseData';
        });
      }
    } catch (e) {
      setState(() {
        _result = 'Network Error: $e\n\nIs your FastAPI server running at $apiUrl?';
      });
    } finally {
      setState(() {
        _isLoading = false;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('🤖 CIFAR-10 Classifier'),
        backgroundColor: Theme.of(context).colorScheme.inversePrimary,
        centerTitle: true,
      ),
      body: SingleChildScrollView(
        padding: EdgeInsets.all(20),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            // Instructions card
            Card(
              color: Colors.blue.shade50,
              child: Padding(
                padding: EdgeInsets.all(16),
                child: Column(
                  children: [
                    Icon(Icons.info_outline, color: Colors.blue, size: 30),
                    SizedBox(height: 8),
                    Text(
                      '📸 Take a photo or select from gallery',
                      style: TextStyle(
                        fontSize: 18,
                        fontWeight: FontWeight.bold,
                        color: Colors.blue.shade800,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
              ),
            ),

            SizedBox(height: 20),

            // Image display
            Container(
              height: 300,
              decoration: BoxDecoration(
                border: Border.all(color: Colors.grey.shade300, width: 2),
                borderRadius: BorderRadius.circular(12),
                color: Colors.grey.shade50,
              ),
              child: _image != null
                  ? ClipRRect(
                borderRadius: BorderRadius.circular(10),
                child: Image.file(
                  _image!,
                  fit: BoxFit.cover,
                  width: double.infinity,
                ),
              )
                  : Center(
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    Icon(Icons.image_outlined,
                        size: 80, color: Colors.grey.shade400),
                    SizedBox(height: 8),
                    Text('No image selected',
                        style: TextStyle(color: Colors.grey.shade600)),
                  ],
                ),
              ),
            ),

            SizedBox(height: 20),

            // Action buttons
            Row(
              children: [
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _isLoading ? null : () => _pickImage(ImageSource.camera),
                    icon: Icon(Icons.camera_alt),
                    label: Text('Camera'),
                    style: ElevatedButton.styleFrom(
                      padding: EdgeInsets.symmetric(vertical: 15),
                    ),
                  ),
                ),
                SizedBox(width: 15),
                Expanded(
                  child: ElevatedButton.icon(
                    onPressed: _isLoading ? null : () => _pickImage(ImageSource.gallery),
                    icon: Icon(Icons.photo_library),
                    label: Text('Gallery'),
                    style: ElevatedButton.styleFrom(
                      padding: EdgeInsets.symmetric(vertical: 15),
                    ),
                  ),
                ),
              ],
            ),

            SizedBox(height: 20),

            // Results card
            Card(
              elevation: 4,
              child: Padding(
                padding: EdgeInsets.all(20),
                child: _isLoading
                    ? Column(
                  children: [
                    CircularProgressIndicator(),
                    SizedBox(height: 15),
                    Text(
                      '🤖 Analyzing image...',
                      style: TextStyle(
                        fontSize: 16,
                        fontWeight: FontWeight.w500,
                      ),
                    ),
                  ],
                )
                    : Column(
                  children: [
                    Icon(
                      _result.contains('Prediction:')
                          ? Icons.check_circle_outline
                          : Icons.help_outline,
                      size: 40,
                      color: _result.contains('Prediction:')
                          ? Colors.green
                          : _result.contains('Error') ? Colors.red : Colors.grey,
                    ),
                    SizedBox(height: 10),
                    Text(
                      _result,
                      style: TextStyle(
                        fontSize: 16,
                        height: 1.5,
                      ),
                      textAlign: TextAlign.center,
                    ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
