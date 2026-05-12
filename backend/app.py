from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_socketio import SocketIO, emit
from ml_infer import predict_stress
import cv2
import numpy as np
import threading
import time
import os

print("DEBUG: Backend app.py starting...")

app = Flask(__name__)
CORS(app)  # ✅ FIXES CORS ERROR
socketio = SocketIO(app, cors_allowed_origins="*")

# Global storage for latest physiological data
latest_physio_data = {
    "hr": None,
    "timestamp": None
}

def hr_score_fn(hr_v):
    """Score heart rate for stress detection"""
    if hr_v < 60:
        return 20  # Low HR, low stress
    if hr_v < 80:
        return 40  # Normal resting HR
    if hr_v < 100:
        return 70  # Elevated HR, moderate stress
    return 90  # High HR, high stress

@app.route("/", methods=["GET"])
def home():
    return "Stress Detection Backend is Running ✅"

# WebSocket event handlers
@socketio.on('connect')
def handle_connect():
    print('🔗 WEBSOCKET CLIENT CONNECTED! Broadcasting current HR data...')
    emit('status', {'message': 'Connected to stress detection server'})
    
    # Send current HR data immediately when client connects
    if latest_physio_data['hr'] is not None:
        emit('physiological_update', {
            'hr': latest_physio_data['hr'],
            'timestamp': latest_physio_data['timestamp']
        })
        print(f'📤 Sent current HR {latest_physio_data["hr"]} to new client')

@socketio.on('disconnect')
def handle_disconnect():
    print('🔌 Client disconnected:', request.sid)

@socketio.on('physiological_data')
def handle_physiological_data(data):
    """Receive real-time physiological data from client"""
    global latest_physio_data

    try:
        hr = data.get('heart_rate')

        if hr is not None:
            latest_physio_data['hr'] = float(hr)

        latest_physio_data['timestamp'] = time.time()

        # Broadcast updated data to all connected clients
        emit('physiological_update', {
            'hr': latest_physio_data['hr'],
            'timestamp': latest_physio_data['timestamp']
        }, broadcast=True, namespace='/')

        print(f"Received physiological data - HR: {hr}")

    except Exception as e:
        emit('error', {'message': f'Invalid physiological data: {str(e)}'})

@socketio.on('get_latest_physio')
def handle_get_latest_physio():
    """Send latest physiological data to client"""
    emit('physiological_update', {
        'hr': latest_physio_data['hr'],
        'timestamp': latest_physio_data['timestamp']
    })

@socketio.on('start_analysis')
def handle_start_analysis(data):
    """Broadcast analysis start signal to all connected clients"""
    duration = data.get('duration', 10)
    print(f'🚀 Analysis started!')

    # Broadcast to all connected clients
    emit('analysis_started', {
        'duration': duration,
        'message': f'Start sending HR data every 2 seconds for {duration} seconds'
    }, broadcast=True, namespace='/')

@app.route("/send_physio_data_test", methods=["POST"])
def send_physio_data():
    """
    REST endpoint to send physiological data
    Expects JSON: {"heart_rate": 75.5}
    """
    try:
        with open('debug.log', 'a') as f:
            f.write("DEBUG: send_physio_data function called - VERSION 3\n")
        print("DEBUG: send_physio_data function called - VERSION 3", flush=True)
        
        global latest_physio_data

        with open('debug.log', 'a') as f:
            f.write("Received physiological data request\n")
        print('Received physiological data request', flush=True)
        
        data = request.get_json()
        if not data:
            print('No data provided in request')
            return jsonify({"error": "No data provided"}), 400

        hr = data.get('heart_rate')
        print(f'Received HR: {hr}')

        if hr is not None:
            latest_physio_data['hr'] = float(hr)
            print(f'Stored HR: {latest_physio_data["hr"]}')

        latest_physio_data['timestamp'] = time.time()

        # Broadcast to WebSocket clients
        print(f'Broadcasting HR {latest_physio_data["hr"]} to all WebSocket clients...')
        emit('physiological_update', {
            'hr': latest_physio_data['hr'],
            'timestamp': latest_physio_data['timestamp']
        }, broadcast=True, namespace='/')
        print('HR data broadcast complete')

        return jsonify({
            "status": "success",
            "message": "Heart rate data received",
            "hr": latest_physio_data['hr']
        })

    except Exception as e:
        with open('debug.log', 'a') as f:
            f.write(f"ERROR in send_physio_data: {str(e)}\n")
        print(f"ERROR in send_physio_data: {str(e)}", flush=True)
        return jsonify({"error": f"Internal error: {str(e)}"}), 500

@app.route("/manual_hr", methods=["POST", "GET"])
def manual_hr():
    """
    Manual heart rate entry endpoint
    Accepts POST with JSON: {"hr": 75} or GET with query param: ?hr=75
    Updates global data and broadcasts via WebSocket
    """
    try:
        if request.method == "GET":
            hr_str = request.args.get('hr')
            if hr_str is None:
                return jsonify({"error": "HR value required as query param, e.g., ?hr=75"}), 400
            hr = float(hr_str)
        else:  # POST
            data = request.get_json()
            if not data or 'hr' not in data:
                return jsonify({"error": "HR value required in JSON"}), 400
            hr = float(data['hr'])

        if hr < 0 or hr > 300:
            return jsonify({"error": "Invalid HR value"}), 400

        global latest_physio_data
        latest_physio_data['hr'] = hr
        latest_physio_data['timestamp'] = time.time()

        # Broadcast to WebSocket clients
        emit('physiological_update', {
            'hr': latest_physio_data['hr'],
            'timestamp': latest_physio_data['timestamp']
        }, broadcast=True, namespace='/')

        return jsonify({
            "status": "success",
            "message": "Manual HR updated",
            "hr": hr
        })

    except Exception as e:
        return jsonify({"error": f"Failed to update HR: {str(e)}"}), 500

@app.route("/predict", methods=["POST"])
def predict():
    """
    Real-time prediction endpoint for individual frames
    Expects image file, combines with latest HR/BP data for stress prediction
    Fusion: 50% HR + 30% BP + 20% Facial
    """
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No image selected"}), 400

        # Read image and convert to numpy array
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if frame is None:
            return jsonify({"error": "Invalid image"}), 400

        # Get facial stress score from ML model (returns prob, smile_flag)
        result = predict_stress(frame)
        if isinstance(result, tuple):
            facial_prob, smile_flag = result
        else:
            facial_prob = result
            smile_flag = False
        facial_score = float(facial_prob) * 100.0  # Convert to 0-100 scale

        # Get latest physiological data
        hr = latest_physio_data.get('hr')

        response = {
            "facial_probability": round(facial_prob, 4),
            "facial_score": round(facial_score, 2),
            "smile_detected": bool(smile_flag)
        }

        # Multimodal fusion: 80% Facial + 20% HR (if available)
        if hr is not None:
            hr_s = hr_score_fn(hr)
            final_stress_score = 0.8 * facial_score + 0.2 * hr_s
            fusion_used = True
            response["hr"] = hr
            response["hr_score"] = hr_s
        else:
            # Use facial score alone if HR not available
            final_stress_score = facial_score
            fusion_used = False
            response["message"] = "Heart rate not provided; using facial analysis only"

        # Determine stress level
        if final_stress_score < 30:
            level = "NO STRESS"
        elif final_stress_score < 60:
            level = "MODERATE STRESS"
        else:
            level = "HIGH STRESS"

        response.update({
            "fusion_used": fusion_used,
            "final_stress_score": round(final_stress_score, 2),
            "stress_level": level
        })

        return jsonify(response)

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

@app.route("/analyze_minute", methods=["POST"])
def analyze_minute():
    """
    Analyze aggregated data from 1-minute window
    Expects JSON with facial_score, hr (optional - uses latest if not provided)
    Fusion: 80% Facial + 20% HR
    """

    data = request.get_json()
    if not data:
        return jsonify({"error": "No data provided"}), 400

    facial_score = data.get("facial_score", 0)
    hr = data.get("hr")
    frame_count = data.get("frame_count", 1)

    # Use latest physiological data if not provided
    global latest_physio_data
    if hr is None and latest_physio_data['hr'] is not None:
        hr = latest_physio_data['hr']

    response = {
        "facial_probability": round(float(facial_score) / 100.0, 4),
        "facial_score": round(facial_score, 2),
        "frames_analyzed": frame_count,
        "fusion_used": False
    }

    # Multimodal fusion: 80% Facial + 20% HR (if available)
    if hr is not None:
        hr_s = hr_score_fn(hr)
        final_stress_score = 0.8 * facial_score + 0.2 * hr_s
        fusion_used = True
        response["hr"] = hr
        response["hr_score"] = hr_s
    else:
        # Use facial score alone if HR not available
        final_stress_score = facial_score
        fusion_used = False
        response["message"] = "Heart rate not provided; using facial analysis only"

    # Determine stress level
    if final_stress_score < 30:
        level = "NO STRESS"
    elif final_stress_score < 60:
        level = "MODERATE STRESS"
    else:
        level = "HIGH STRESS"

    response.update({
        "fusion_used": fusion_used,
        "final_stress_score": round(final_stress_score, 2),
        "stress_level": level
    })

    return jsonify(response)

# New endpoint for frontend to poll latest physiological data
@app.route("/get_latest_physio", methods=["GET"])
def get_latest_physio():
    """
    REST endpoint for frontend to fetch latest physiological data
    Returns JSON: {"hr": value, "timestamp": value} or {"error": "No data available"}
    """
    if latest_physio_data['hr'] is not None:
        return jsonify({
            "hr": latest_physio_data['hr'],
            "timestamp": latest_physio_data['timestamp']
        })
    else:
        return jsonify({"error": "No physiological data available"}), 404

# New route to serve the manual HR entry page
@app.route("/manual_hr_page", methods=["GET"])
def manual_hr_page():
    """
    Serve a simple HTML page for manual HR entry
    """
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Manual HR Entry</title>
    </head>
    <body>
        <h1>Manual Heart Rate Entry</h1>
        <form id="hrForm">
            <label for="hr">Heart Rate:</label>
            <input type="number" id="hr" name="hr" min="0" max="300" required>
            <button type="submit">Submit</button>
        </form>
        <div id="response"></div>
        
        <script>
            document.getElementById('hrForm').addEventListener('submit', async function(event) {
                event.preventDefault();
                const hr = document.getElementById('hr').value;
                try {
                    const response = await fetch('/manual_hr', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ hr: parseFloat(hr) })
                    });
                    const data = await response.json();
                    document.getElementById('response').innerText = JSON.stringify(data, null, 2);
                } catch (error) {
                    document.getElementById('response').innerText = 'Error: ' + error.message;
                }
            });
        </script>
    </body>
    </html>
    """
    return html_content

if __name__ == "__main__":
    port = int(os.environ.get('PORT', 5001))  # Default to 5001 if PORT not set
    print(f"🚀 Starting Stress Detection Server with WebSocket support...")
    print(f"📡 Server accessible at: http://127.0.0.1:{port}")
    socketio.run(app, host="0.0.0.0", port=port, debug=False)
