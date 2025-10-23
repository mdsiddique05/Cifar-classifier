FastAPI CIFAR-10 prediction server

Files:
- app.py: FastAPI server that loads your Keras model and exposes /predict
- requirements.txt: Python dependencies
- Dockerfile: container image for deployment

Quick start (local):

1. Create and activate a virtualenv (optional but recommended)

2. Install dependencies:

   pip install -r requirements.txt

3. Make sure your model (`cifar10_model.keras` or `cifar10_model.h5`) sits one level above this `server/` directory (same level as `imgclassifier/`).

4. Run the server:

   uvicorn app:app --reload --host 0.0.0.0 --port 8000

5. Test with curl (replace image.jpg):

   curl -F "file=@image.jpg" http://localhost:8000/predict

Docker:

  docker build -t cifar10-server .
  docker run -p 8000:8000 -v "$(pwd)/..:/app:ro" cifar10-server

Flutter client snippet (multipart POST):

Use `http` and `image_picker` packages to select an image and POST to /predict.

Next steps:
- Add authentication and rate limiting for production
- Use TFLite on-device for faster, offline predictions
- Add model warming and batching for high throughput
