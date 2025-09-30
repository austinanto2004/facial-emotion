import os
import sys
import urllib.request
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model
import cv2
import numpy as np

# --- 0. Configuration & Global Paths ---

# Ensure the 'os' module is imported for environment variables

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(PROJECT_ROOT, 'uploads')
SORTED_FOLDER = os.path.join(PROJECT_ROOT, 'sorted_photos')

# --- Model File Paths (Local Names) ---
EMOTION_MODEL_PATH = "emotion_model.h5"
AGE_MODEL_PATH = "age_net.caffemodel"
AGE_PROTO_PATH = "age_deploy.prototxt"
GENDER_MODEL_PATH = "gender_net.caffemodel"
GENDER_PROTO_PATH = "gender_deploy.prototxt"

# --- Model Download URLs (Read from Environment Variables for Render) ---
# NOTE: The second argument is a placeholder/fallback URL for local testing.
# On Render, you must provide your verified public download links for these KERNEL and WEIGHT files!
EMOTION_MODEL_URL = os.environ.get('MODEL_DOWNLOAD_URL', 'http://placeholder.url/emotion.hdf5') 
AGE_MODEL_URL = os.environ.get('AGE_MODEL_URL', 'http://placeholder.url/age.caffemodel')
AGE_PROTO_URL = os.environ.get('AGE_PROTO_URL', 'http://placeholder.url/age.prototxt')
GENDER_MODEL_URL = os.environ.get('GENDER_MODEL_URL', 'http://placeholder.url/gender.caffemodel')
GENDER_PROTO_URL = os.environ.get('GENDER_PROTO_URL', 'http://placeholder.url/gender.prototxt')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Age and Gender Prediction Lists
AGE_LIST = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
GENDER_LIST = ['Male', 'Female']
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)

# Flask App Setup
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SORTED_FOLDER'] = SORTED_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100 Megabytes limit

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SORTED_FOLDER, exist_ok=True)


# --- 1. GLOBAL MODEL LOADING (Download if missing and initialize) ---

def download_if_missing(file_path, url):
    """Downloads a file if it does not exist locally."""
    if not os.path.exists(file_path):
        print(f"[INFO] Downloading {file_path} from URL defined in ENV...")
        try:
            # Use urllib.request for simple file download
            urllib.request.urlretrieve(url, file_path)
            print(f"[INFO] {file_path} downloaded successfully.")
        except Exception as e:
            print(f"FATAL ERROR: Failed to download {file_path}. Check the ENV URL. Error: {e}")
            sys.exit(1)

try:
    # 1. Download all required model files (Emotion, Age, Gender)
    download_if_missing(EMOTION_MODEL_PATH, EMOTION_MODEL_URL)
    download_if_missing(AGE_MODEL_PATH, AGE_MODEL_URL)
    download_if_missing(AGE_PROTO_PATH, AGE_PROTO_URL)
    download_if_missing(GENDER_MODEL_PATH, GENDER_MODEL_URL)
    download_if_missing(GENDER_PROTO_PATH, GENDER_PROTO_URL)

    # 2. Initialize Models
    
    # Emotion Model (Keras/TensorFlow HDF5)
    model = load_model(EMOTION_MODEL_PATH, compile=False)
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Face Detector (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    
    # Age and Gender Models (OpenCV DNN Caffe)
    age_net = cv2.dnn.readNetFromCaffe(AGE_PROTO_PATH, AGE_MODEL_PATH)
    gender_net = cv2.dnn.readNetFromCaffe(GENDER_PROTO_PATH, GENDER_MODEL_PATH)

    # 3. Create necessary sub-folders for sorted results
    for label in emotion_labels:
        os.makedirs(os.path.join(SORTED_FOLDER, label), exist_ok=True)
    os.makedirs(os.path.join(SORTED_FOLDER, 'No_Face'), exist_ok=True) 

except Exception as e:
    print(f"FATAL ERROR during model initialization. Please check file paths/download URLs. Error: {e}")
    sys.exit(1)

print("[INFO] All models loaded. Flask server ready.")


# --- 2. Core Processing Function ---

def process_and_sort_image(file_path, filename):
    """
    Analyzes the image for face, emotion, age, and gender, 
    and sorts the file based on the detected emotion.
    Returns a dictionary of results.
    """
    try:
        frame = cv2.imread(file_path)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(30, 30))

        # Check for face detection
        if len(faces) == 0:
            print("[WARN] No face detected.")
            destination = os.path.join(app.config['SORTED_FOLDER'], 'No_Face', filename)
            os.rename(file_path, destination)
            return {
                "emotion": "N/A",
                "age": "N/A",
                "gender": "N/A",
                "message": "No face detected. File moved to the 'No_Face' folder."
            }

        # Process the largest face found (assuming one primary subject)
        x, y, w, h = faces[0]

        # 1. EMOTION PREDICTION (Keras Model)
        roi_gray = gray[y:y + h, x:x + w]
        # Resize to 48x48 and normalize
        cropped_img = np.expand_dims(np.expand_dims(cv2.resize(roi_gray, (48, 48)), -1), 0) / 255.0
        
        emotion_prediction = model.predict(cropped_img)
        emotion_index = np.argmax(emotion_prediction)
        dominant_emotion = emotion_labels[emotion_index]

        # 2. AGE & GENDER PREDICTION (OpenCV DNN Caffe Models)
        face_img = frame[y:y+h, x:x+w].copy()
        
        # Create the blob input for the Caffe models
        blob = cv2.dnn.blobFromImage(face_img, 1.0, (227,227), MODEL_MEAN_VALUES, swapRB=False)
        
        # Predict Age
        age_net.setInput(blob)
        age_preds = age_net.forward()
        age = AGE_LIST[age_preds[0].argmax()]
        
        # Predict Gender
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = GENDER_LIST[gender_preds[0].argmax()]

        # 3. Move the File (Sorting)
        destination_folder = os.path.join(app.config['SORTED_FOLDER'], dominant_emotion)
        destination_file = os.path.join(destination_folder, filename)
        os.rename(file_path, destination_file)
        
        # 4. Return detailed results
        return {
            "emotion": dominant_emotion,
            "age": age,
            "gender": gender,
            "message": f"Emotion: {dominant_emotion}. Age: {age}. Gender: {gender}. File sorted successfully."
        }
        
    except Exception as e:
        print(f"[ERROR] Processing failed for {filename}: {e}")
        return {
            "emotion": "Error",
            "age": "Error",
            "gender": "Error",
            "message": f"Processing failed due to an error: {e}"
        }


# --- 3. Flask Routes ---

def allowed_file(filename):
    """Checks if the file extension is allowed."""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def index():
    """Renders the main upload page."""
    return render_template('index.html')

@app.route('/upload', methods=['GET', 'POST']) # ADDED 'GET' METHOD HERE
def upload_file():
    """Handles file upload and processing."""
    
    # If the request is GET, redirect to the index page
    if request.method == 'GET':
        return redirect(url_for('index'))
    
    # If the request is POST (form submission), proceed with file handling
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        return redirect(request.url)

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        # 1. Save file temporarily
        file.save(file_path)
        
        # 2. Process and sort the image
        result_data = process_and_sort_image(file_path, filename) 
        
        # 3. Render results page with detailed data
        return render_template('results.html', 
                                emotion=result_data['emotion'],
                                age=result_data['age'],
                                gender=result_data['gender'],
                                result_message=result_data['message'])

    return redirect(url_for('index'))

if __name__ == '__main__':
    # Running the app locally
    app.run(debug=True)
