# Coffee Bean Classifier (FastAPI)

Simple FastAPI app that streams webcam frames and overlays live coffee-bean roast predictions from a TensorFlow Keras model.

## Contents
- `app.py` — FastAPI app, camera capture, preprocessing, inference and MJPEG streaming.
- `final_coffee_bean_classifier.h5` — pretrained Keras model (place your model here).
- `requirements.txt` — Python dependencies.

## Requirements
- Python 3.8+
- See `requirements.txt` for pinned packages (fastapi, uvicorn, numpy, opencv-python-headless, tensorflow).

## Install
Create a virtual environment and install requirements:
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Or install directly:
```bash
pip install fastapi uvicorn numpy opencv-python-headless tensorflow
```

## Run
Start the server with uvicorn:
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Open http://localhost:8000/ for a health message and http://localhost:8000/video_feed for the live MJPEG stream.

## How it works (brief)
- `app.py` captures frames from the default camera (`cv2.VideoCapture(0)`).
- Each frame is preprocessed (resize, normalize) to match the model input size.
- Model predictions are converted to a label + confidence and drawn on the frame.
- Frames are encoded as JPEG and streamed via a multipart MJPEG response.

## Configuration
- Model file: replace `final_coffee_bean_classifier.h5` or change the path in `app.py`.
- Input size: update `img_height` and `img_width` in `app.py` to match your model.
- Classes: edit `class_names` in `app.py` to match your trained label order.
- Camera: change the `cv2.VideoCapture(0)` index in `generate_frames()` if you need a different device.
- Headless servers: use `opencv-python-headless` (already in `requirements.txt`) to avoid GUI dependencies.

## Endpoints
- GET `/` — health/status message
- GET `/video_feed` — MJPEG stream (Content-Type: multipart/x-mixed-replace; boundary=frame)

## Troubleshooting
- "Could not open camera": verify camera permissions and index; run `ls /dev/video*` to list devices on Linux.
- Model load or compatibility errors: ensure TensorFlow version matches how the model was saved.
- High latency: consider lowering frame size or running inference on a GPU.

## Optional improvements
- Expose model path and camera index via environment variables.
- Add Dockerfile for containerized deployment.
- Add authentication, logging, and graceful shutdown handling.

## License
Add your chosen license (e.g., MIT) to this repository.
