import argparse
import io
import base64
import os
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict

import cv2
import numpy as np
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, Response, send_from_directory, jsonify, session
from werkzeug.utils import secure_filename
from ultralytics import YOLO

# Configuration
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
MODEL_PATH = r'C:\Users\sithu\Desktop\cattless\model\model\runs\detect\train4\weights\best.pt'
DETECTIONS_LOG_FILE = 'detection_logs.json'

# Initialize Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 100 * 1024 * 1024  # 100MB max file size
app.secret_key = 'your-secret-key-change-this-in-production'

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Load YOLO model
print("Loading YOLO model...")
model = YOLO(MODEL_PATH)
print("Model loaded successfully!")

# Global variables for webcam control
webcam_active = False
video_capture = None

# Simple user credentials
USERS = {
    'admin': 'admin123',
    'user': 'user123'
}

# Detection statistics storage
detection_stats = {
    'total_detections': 0,
    'breed_counts': defaultdict(int),
    'detection_history': [],
    'daily_stats': defaultdict(int),
    'processing_times': []
}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def login_required(f):
    """Decorator to protect routes"""
    from functools import wraps
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'logged_in' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


def log_detection(breed, confidence, processing_time):
    """Log detection for analytics"""
    detection_stats['total_detections'] += 1
    detection_stats['breed_counts'][breed] += 1
    detection_stats['processing_times'].append(processing_time)
    
    # Keep only last 100 processing times
    if len(detection_stats['processing_times']) > 100:
        detection_stats['processing_times'] = detection_stats['processing_times'][-100:]
    
    # Log with timestamp
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    date_key = datetime.now().strftime('%Y-%m-%d')
    detection_stats['daily_stats'][date_key] += 1
    
    detection_stats['detection_history'].append({
        'timestamp': timestamp,
        'breed': breed,
        'confidence': confidence,
        'processing_time': processing_time
    })
    
    # Keep only last 1000 detections
    if len(detection_stats['detection_history']) > 1000:
        detection_stats['detection_history'] = detection_stats['detection_history'][-1000:]


def load_detection_logs():
    """Load detection logs from file"""
    global detection_stats
    try:
        if os.path.exists(DETECTIONS_LOG_FILE):
            with open(DETECTIONS_LOG_FILE, 'r') as f:
                data = json.load(f)
                detection_stats.update(data)
                detection_stats['breed_counts'] = defaultdict(int, detection_stats.get('breed_counts', {}))
                detection_stats['daily_stats'] = defaultdict(int, detection_stats.get('daily_stats', {}))
    except Exception as e:
        print(f"Error loading detection logs: {e}")


def save_detection_logs():
    """Save detection logs to file"""
    try:
        data = {
            'total_detections': detection_stats['total_detections'],
            'breed_counts': dict(detection_stats['breed_counts']),
            'detection_history': detection_stats['detection_history'][-1000:],
            'daily_stats': dict(detection_stats['daily_stats']),
            'processing_times': detection_stats['processing_times'][-100:]
        }
        with open(DETECTIONS_LOG_FILE, 'w') as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"Error saving detection logs: {e}")


# Load existing logs on startup
load_detection_logs()


# ==================== ROUTES ====================

@app.route('/')
def index():
    """Landing page"""
    if 'logged_in' in session:
        return render_template('index.html')
    return redirect(url_for('login'))


@app.route('/login', methods=['GET', 'POST'])
def login():
    """Handle login"""
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username in USERS and USERS[username] == password:
            session['logged_in'] = True
            session['username'] = username
            return redirect(url_for('index'))
        else:
            return render_template('login.html', error='Invalid username or password')
    
    return render_template('login.html')


@app.route('/logout')
def logout():
    """Handle logout"""
    session.clear()
    return redirect(url_for('login'))


@app.route('/first')
@login_required
def first():
    """Main dashboard page"""
    return render_template("first.html")


@app.route('/chart')
@login_required
def chart():
    """Analytics and charts page"""
    return render_template("performance.html")


@app.route('/performance')
@login_required
def performance():
    """Performance metrics page"""
    return render_template("performance.html")


@app.route('/image')
@login_required
def image():
    """Image upload page"""
    return render_template("image.html")


@app.route('/webcam')
@login_required
def webcam():
    """Webcam detection page"""
    return render_template('webcam.html')


# ==================== API ENDPOINTS FOR ANALYTICS ====================

@app.route('/api/stats')
@login_required
def get_stats():
    """Get detection statistics for charts"""
    # Calculate average processing time
    avg_processing_time = (
        sum(detection_stats['processing_times']) / len(detection_stats['processing_times'])
        if detection_stats['processing_times'] else 0
    )
    
    # Get top breeds
    top_breeds = sorted(
        detection_stats['breed_counts'].items(),
        key=lambda x: x[1],
        reverse=True
    )[:10]
    
    # Get last 30 days of data
    thirty_days_ago = datetime.now() - timedelta(days=30)
    daily_data = {}
    for i in range(30):
        date = (thirty_days_ago + timedelta(days=i)).strftime('%Y-%m-%d')
        daily_data[date] = detection_stats['daily_stats'].get(date, 0)
    
    # Recent detections
    recent_detections = detection_stats['detection_history'][-20:][::-1]
    
    return jsonify({
        'success': True,
        'stats': {
            'total_detections': detection_stats['total_detections'],
            'unique_breeds': len(detection_stats['breed_counts']),
            'avg_processing_time': round(avg_processing_time, 2),
            'top_breeds': [{'breed': breed, 'count': count} for breed, count in top_breeds],
            'daily_detections': daily_data,
            'recent_detections': recent_detections
        }
    })


@app.route('/api/breed_distribution')
@login_required
def breed_distribution():
    """Get breed distribution data"""
    breed_data = [
        {'breed': breed, 'count': count}
        for breed, count in sorted(
            detection_stats['breed_counts'].items(),
            key=lambda x: x[1],
            reverse=True
        )
    ]
    
    return jsonify({
        'success': True,
        'data': breed_data
    })


@app.route('/api/timeline')
@login_required
def timeline():
    """Get detection timeline data"""
    timeline_data = defaultdict(int)
    
    for detection in detection_stats['detection_history'][-200:]:
        try:
            timestamp = datetime.strptime(detection['timestamp'], '%Y-%m-%d %H:%M:%S')
            hour_key = timestamp.strftime('%Y-%m-%d %H:00')
            timeline_data[hour_key] += 1
        except:
            continue
    
    sorted_timeline = sorted(timeline_data.items())
    
    return jsonify({
        'success': True,
        'data': [
            {'time': time_key, 'count': count}
            for time_key, count in sorted_timeline
        ]
    })


# ==================== SERVE OUTPUT FILES ====================

@app.route('/outputs/<filename>')
@login_required
def serve_output(filename):
    """Serve processed files"""
    return send_from_directory(app.config['OUTPUT_FOLDER'], filename)


# ==================== IMAGE PREDICTION ====================

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    """Handle image upload and prediction"""
    start_time = time.time()
    
    try:
        if 'file' not in request.files:
            return render_template('image.html', error="No file uploaded")

        file = request.files['file']

        if file.filename == '':
            return render_template('image.html', error="No file selected")

        if not allowed_file(file.filename):
            return render_template('image.html', error="Invalid file type. Please upload JPG, JPEG, or PNG files only.")

        filename = secure_filename(file.filename) if file.filename else 'frame.jpg'
        
        # Read image
        img_bytes = file.read()
        img = Image.open(io.BytesIO(img_bytes))
        
        # Run prediction
        results = model.predict(source=img, conf=0.25, verbose=False)
        
        processing_time = round((time.time() - start_time) * 1000, 2)
        
        # Get annotated image
        result_img = results[0].plot()
        result_pil = Image.fromarray(result_img)
        
        # Convert to base64
        img_buffer = io.BytesIO()
        result_pil.save(img_buffer, format='PNG')
        img_buffer.seek(0)
        img_base64 = base64.b64encode(img_buffer.read()).decode('utf-8')
        
        # Get detection details
        detections = []
        for box in results[0].boxes:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = model.names[class_id]
            
            # Log detection
            log_detection(class_name, confidence, processing_time)
            
            detections.append({
                'breed': class_name,
                'confidence': f"{confidence:.2%}"
            })
        
        # Save logs periodically
        if detection_stats['total_detections'] % 10 == 0:
            save_detection_logs()
        
        return render_template('image.html', 
                             detection_results=img_base64,
                             detections=detections,
                             processing_time=processing_time)
    
    except Exception as e:
        print(f"Error in predict: {str(e)}")
        return render_template('image.html', error=f"Error processing image: {str(e)}")


# ==================== WEBCAM PREDICTION ====================

def generate_webcam():
    """Generate frames from webcam with detection"""
    global webcam_active
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    # Set webcam properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    webcam_active = True
    frame_count = 0
    
    try:
        while webcam_active:
            success, frame = cap.read()
            
            if not success:
                break
            
            frame_count += 1
            
            # Process every other frame for performance
            if frame_count % 2 == 0:
                start_time = time.time()
                results = model(frame, conf=0.25, verbose=False)
                annotated_frame = results[0].plot()
                processing_time = round((time.time() - start_time) * 1000, 2)
                
                # Log detections occasionally
                if frame_count % 30 == 0:
                    for box in results[0].boxes:
                        class_id = int(box.cls[0])
                        confidence = float(box.conf[0])
                        class_name = model.names[class_id]
                        log_detection(class_name, confidence, processing_time)
            else:
                annotated_frame = frame
            
            # Encode frame
            ret, jpeg = cv2.imencode('.jpg', annotated_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            
            if not ret:
                continue
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            
    finally:
        cap.release()
        webcam_active = False
        save_detection_logs()
        print("Webcam released")


@app.route('/video_feed')
@login_required
def video_feed():
    """Video streaming route"""
    return Response(generate_webcam(),
                   mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/stop_webcam', methods=['POST'])
@login_required
def stop_webcam():
    """Stop webcam stream"""
    global webcam_active
    webcam_active = False
    time.sleep(0.5)
    save_detection_logs()
    return redirect(url_for('webcam'))


# ==================== ERROR HANDLERS ====================

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    if 'logged_in' in session:
        return redirect(url_for('index'))
    return redirect(url_for('login'))


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    print(f"Internal error: {error}")
    return "Internal server error", 500


# ==================== SHUTDOWN HANDLER ====================

import atexit

def shutdown_handler():
    """Save logs on shutdown"""
    print("Saving detection logs...")
    save_detection_logs()
    print("Logs saved successfully!")

atexit.register(shutdown_handler)


# ==================== MAIN ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cattle Breed Detection Flask App")
    parser.add_argument("--port", default=5000, type=int, help="Port number")
    parser.add_argument("--host", default="0.0.0.0", type=str, help="Host address")
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"🐄 Cattle Breed Detection System")
    print(f"{'='*60}")
    print(f"Model: {MODEL_PATH}")
    print(f"Number of breeds: {len(model.names)}")
    print(f"Server: http://localhost:{args.port}")
    print(f"{'='*60}")
    print(f"📄 Available Pages:")
    print(f"  / or /index        - Landing page")
    print(f"  /first             - Main dashboard")
    print(f"  /image             - Image detection")
    print(f"  /webcam            - Live webcam detection")
    print(f"  /chart             - Analytics & charts")
    print(f"  /performance       - Performance metrics")
    print(f"{'='*60}")
    print(f"🔑 Default credentials:")
    print(f"  Username: admin | Password: admin123")
    print(f"  Username: user  | Password: user123")
    print(f"{'='*60}\n")
    
    app.run(host=args.host, port=args.port, debug=False, threaded=True)