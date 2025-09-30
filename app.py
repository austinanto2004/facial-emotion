import os
import cv2
import numpy as np
import shutil
import sys
import urllib.request # Added for downloading the model
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# --- Configuration ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, 'uploads')
SORTED_FOLDER = os.path.join(PROJECT_ROOT, 'sorted_photos')
EMOTION_MODEL_PATH = "emotion_model.h5"
EMOTION_MODEL_URL = "https://github.com/atulapra/Emotion-detection/raw/master/models/fer2013_mini_XCEPTION.102-0.66.hdf5"
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SORTED_FOLDER'] = SORTED_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024 

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SORTED_FOLDER, exist_ok=True)


# --- 1. GLOBAL MODEL LOADING (Self-Contained) ---

# --- 1. GLOBAL MODEL LOADING (Final Check for local file only) ---
try: # <--- Make sure this line has a colon!
    if not os.path.exists(EMOTION_MODEL_PATH):
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
        # ... (error message omitted for brevity)
        sys.exit(1)
        
    # All these lines MUST be indented under 'try'
    model = load_model(EMOTION_MODEL_PATH, compile=False)
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Line 47 from your error trace:
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    # Lines following the problem line:
    # (These MUST also be indented)
    for label in emotion_labels:
        os.makedirs(os.path.join(SORTED_FOLDER, label), exist_ok=True)
    os.makedirs(os.path.join(SORTED_FOLDER, 'No_Face'), exist_ok=True) 

# <--- THIS BLOCK IS REQUIRED after 'try' if you want error handling
except Exception as e:
    print(f"FATAL ERROR during model loading: {e}")
    sys.exit(1)

print("[INFO] All models loaded. Flask server ready.")


# --- 2. HELPER FUNCTIONS ---

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def process_and_sort_image(file_path, filename):
    """Detects emotion and moves the file to the corresponding folder."""
    
    frame = cv2.imread(file_path)
    if frame is None:
        # Move the unreadable file to No_Face to avoid deletion
        shutil.move(file_path, os.path.join(app.config['SORTED_FOLDER'], 'No_Face', filename))
        return "Failed to read image file. Moved to 'No_Face' folder."
        
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))

    if len(faces) == 0:
        # Move to a general folder if no face is detected
        shutil.move(file_path, os.path.join(app.config['SORTED_FOLDER'], 'No_Face', filename))
        return f"No face detected. Moved to 'No_Face' folder."

    # --- PROCESS DOMINANT FACE (First detected face) ---
    (x, y, w, h) = faces[0]
    roi_gray = cv2.resize(gray[y:y+h, x:x+w], (64, 64))
    
    # Preprocessing for the Keras model
    roi = roi_gray.astype("float") / 255.0
    roi = img_to_array(roi)
    roi = np.expand_dims(roi, axis=0)
    
    preds = model.predict(roi, verbose=0)[0]
    dominant_emotion = emotion_labels[np.argmax(preds)]

    # --- Move the File ---
    destination_dir = os.path.join(app.config['SORTED_FOLDER'], dominant_emotion)
    shutil.move(file_path, os.path.join(destination_dir, filename))
    
    return f"The dominant expression of the image is '{dominant_emotion}' "


# --- 3. FLASK ROUTES ---

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            return redirect(request.url)
            
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Save the file to the 'uploads' folder first
            file.save(file_path)
            
            # CALL THE AI PROCESSING FUNCTION, which moves the file to 'sorted_photos'
            result_message = process_and_sort_image(file_path, filename)
            
            return render_template('results.html', result_message=result_message)
            
    return render_template('index.html')

if __name__ == '__main__':
    # Using '0.0.0.0' makes it accessible on the local network (useful for testing on other devices)
    app.run(host='0.0.0.0', port=5000, debug=True)