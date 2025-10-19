from fastapi import FastAPI, Response
from fastapi.responses import StreamingResponse
import cv2
import numpy as np
import tensorflow as tf
import io

app = FastAPI()

# Load your trained model (update path accordingly)
model = tf.keras.models.load_model('final_coffee_bean_classifier.h5')

# Define class_names (load from dataset or save after training)
class_names = ['Light', 'Medium', 'Dark']  # Replace with your actual class names list
img_height, img_width = 224, 224  # Model input size

def preprocess_frame(frame):
    # Convert image from BGR (OpenCV format) to RGB
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize
    img_resized = cv2.resize(img_rgb, (img_width, img_height))
    # Normalize
    img_normalized = img_resized / 255.0
    # Expand dims for batch size 1
    img_batch = np.expand_dims(img_normalized, axis=0)
    return img_batch

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocess the frame and make prediction
        input_img = preprocess_frame(frame)
        preds = model.predict(input_img)
        class_idx = np.argmax(preds[0])
        confidence = preds[0][class_idx]
        predicted_class = class_names[class_idx]

        # Overlay prediction text on frame
        label = f"{predicted_class}: {confidence:.2f}"
        cv2.putText(frame, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        # Yield frame in multipart format for streaming
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()

@app.get('/')
def index():
    return {"message": "FastAPI Coffee Bean Classifier Running"}

@app.get('/video_feed')
def video_feed():
    return StreamingResponse(generate_frames(),
                             media_type='multipart/x-mixed-replace; boundary=frame')
