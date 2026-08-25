# Driver-Drowsiness-detection-using-pi-4

```
# project.py - Fully Systemd-safe, Headless, Automatic USB Camera

import time
import os
import logging
import cv2
import RPi.GPIO as GPIO
from RPLCD.i2c import CharLCD
from flask import Flask, Response

# ---------------- Logging ---------------- #
LOG_FILE = "/home/pi/DriverDrowsyProject/drowsy.log"
logging.basicConfig(filename=LOG_FILE,
                    level=logging.INFO,
                    format='%(asctime)s:%(levelname)s:%(message)s')
logging.info("Starting Driver Drowsiness Detection Project")

# ---------------- GPIO Setup ---------------- #
GPIO.setwarnings(False)
GPIO.setmode(GPIO.BCM)
BUZZER_PIN = 18
GPIO.setup(BUZZER_PIN, GPIO.OUT)
GPIO.output(BUZZER_PIN, GPIO.LOW)

# ---------------- LCD Setup ---------------- #
time.sleep(2)  # Ensure I2C bus ready
lcd = CharLCD('PCF8574', 0x27)

def set_lcd_message(line1="", line2=""):
    try:
        lcd.clear()
        lcd.write_string(line1)
        lcd.cursor_pos = (1, 0)
        lcd.write_string(line2)
    except Exception as e:
        logging.error(f"LCD write error: {e}")

set_lcd_message("System Ready", "Monitoring...")

# ---------------- Camera Setup ---------------- #
def init_camera(device_index=0):
    """Initialize USB camera and retry until it works"""
    cam = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
    start_time = time.time()
    while not cam.isOpened():
        logging.warning(f"Camera /dev/video{device_index} not ready, retrying...")
        cam.release()
        time.sleep(1)
        cam = cv2.VideoCapture(device_index, cv2.CAP_V4L2)
        if time.time() - start_time > 30:
            logging.error("Camera could not be opened after 30 seconds")
            raise RuntimeError("Cannot open camera")
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
    logging.info(f"Camera /dev/video{device_index} opened successfully")
    time.sleep(1)  # warm-up
    return cam

camera = init_camera(0)  # Use /dev/video0

# ---------------- Haar Cascades ---------------- #
face_cascade_path = os.path.join(os.getcwd(), 'haarcascade_frontalface_default.xml')
eye_cascade_path  = os.path.join(os.getcwd(), 'haarcascade_eye.xml')

face_cascade = cv2.CascadeClassifier(face_cascade_path)
eye_cascade  = cv2.CascadeClassifier(eye_cascade_path)

if face_cascade.empty() or eye_cascade.empty():
    logging.error("Haar cascade files not loaded correctly")
    raise RuntimeError("Haar cascades missing")

# ---------------- Drowsiness Detection ---------------- #
EYE_BUFFER_LENGTH = 25
eye_buffer = []
ALERT_ACTIVE = False

def detect_drowsiness(gray, frame):
    global eye_buffer, ALERT_ACTIVE
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    drowsy = False

    for (x, y, w, h) in faces:
        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]
        eyes = eye_cascade.detectMultiScale(roi_gray)

        if len(eyes) >= 2:
            eye_buffer.append(0)
        else:
            eye_buffer.append(1)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), (0,255,0), 2)

    if len(eye_buffer) > EYE_BUFFER_LENGTH:
        eye_buffer = eye_buffer[-EYE_BUFFER_LENGTH:]

    if len(eye_buffer) > 0 and sum(eye_buffer)/len(eye_buffer) > 0.5:
        drowsy = True
        ALERT_ACTIVE = True
        GPIO.output(BUZZER_PIN, GPIO.HIGH)
    else:
        drowsy = False
        ALERT_ACTIVE = False
        GPIO.output(BUZZER_PIN, GPIO.LOW)

    return "DROWSY!" if drowsy else "Alert"

# ---------------- Flask App ---------------- #
app = Flask(__name__)

def generate_frames():
    while True:
        ret, frame = camera.read()
        while not ret or frame is None:
            logging.warning("Camera frame not ready, retrying...")
            time.sleep(0.1)
            ret, frame = camera.read()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        state_text = detect_drowsiness(gray, frame)

        set_lcd_message("Driver Status:", state_text)
        cv2.putText(frame, state_text, (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return '''
    <html><body style="background-color:black; color:white; text-align:center;">
    <h1>🚗 Driver Drowsiness Detection</h1>
    <img src="/video" width="640" height="480">
    </body></html>
    '''

# ---------------- Main ---------------- #
if __name__ == '__main__':
    try:
        logging.info("Starting Flask server")
        app.run(host='0.0.0.0', port=5000, threaded=True)
    except Exception as e:
        logging.error(f"Error in main loop: {e}")
    finally:
        if camera is not None:
            camera.release()
        GPIO.output(BUZZER_PIN, GPIO.LOW)
        GPIO.cleanup()
        lcd.clear()
        logging.info("Shutdown complete")






```
