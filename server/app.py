from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image
import io
import tensorflow as tf
import os

app = FastAPI(title="CIFAR-10 Prediction API")

# 1. Update MODEL_PATH to point to your .tflite model
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'imgclassifier', 'assets', 'cifar10_model.tflite')

interpreter = None

@app.on_event("startup")
def load_model():
    # 2. Load the TFLite model using tf.lite.Interpreter
    global interpreter
    try:
        interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
        interpreter.allocate_tensors() # This is a crucial step
        print(f"Loaded TFLite model from {MODEL_PATH}")
    except Exception as e:
        print(f"Error: could not load model: {e}")
        interpreter = None


LABELS = []
labels_file = os.path.join(os.path.dirname(__file__), '..', 'imgclassifier', 'assets', 'labels.txt')
if os.path.exists(labels_file):
    with open(labels_file, 'r') as f:
        LABELS = [l.strip() for l in f.readlines() if l.strip()]
else:
    # default CIFAR-10 labels
    LABELS = ['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']


def preprocess_image(img: Image.Image):
    # CIFAR-10 expects 32x32 RGB images, normalized to [0,1]
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img = img.resize((32,32))
    arr = np.array(img).astype('float32') / 255.0
    arr = np.expand_dims(arr, 0)
    return arr


@app.post('/predict')
async def predict(file: UploadFile = File(...)):
    if interpreter is None:
        return JSONResponse(status_code=503, content={"error": "Model not loaded on server"})

    contents = await file.read()
    try:
        img = Image.open(io.BytesIO(contents))
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": "Invalid image file", "detail": str(e)})

    # 3. Use the interpreter for prediction
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    x = preprocess_image(img)

    # Set the input tensor
    interpreter.set_tensor(input_details[0]['index'], x)

    # Run inference
    interpreter.invoke()

    # Get the output tensor
    preds = interpreter.get_tensor(output_details[0]['index'])

    probs = preds[0].tolist()
    top_idx = int(np.argmax(probs))
    result = {
        "prediction": LABELS[top_idx] if top_idx < len(LABELS) else str(top_idx),
        "probabilities": probs,
        "top_index": top_idx
    }
    return result

