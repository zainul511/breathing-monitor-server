from flask import Flask, request, jsonify, render_template
from flask_socketio import SocketIO, emit
import numpy as np
from collections import deque
from threading import Lock
from sklearn.decomposition import PCA
import time

app = Flask(__name__)

socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Initialize circular buffers
data_buffer = {
    'timestamps': deque(maxlen=1000),
    'sensor1_x': deque(maxlen=1000),
    'sensor1_y': deque(maxlen=1000),
    'sensor1_z': deque(maxlen=1000),
    'sensor2_x': deque(maxlen=1000),
    'sensor2_y': deque(maxlen=1000),
    'sensor2_z': deque(maxlen=1000),
    'sensor3_x': deque(maxlen=1000),
    'sensor3_y': deque(maxlen=1000),
    'sensor3_z': deque(maxlen=1000)
}

# Initialize PCA and EMA parameters
pca = PCA(n_components=1)
ema_alpha = 0.1
ema_values = {f'sensor{i}': 0.0 for i in range(1, 4)}
data_lock = Lock()

# Track connected clients
connected_clients = 0

@app.route('/')
def index():
    return jsonify({"status": "Server is running"})

@app.route('/dashboard')
def dashboard():
    return render_template('index.html')

@app.route('/data', methods=['POST'])
def receive_data():
    data = request.get_json()
    parsed_data = parse_sensor_data(data)
    
    if not parsed_data:
        return jsonify({"error": "Invalid data format"}), 400
    
    add_to_buffer(parsed_data)
    
    # Process data and emit via WebSocket
    processed = process_sensor_data()
    
    # Create data packet with additional metadata
    data_packet = {
        'timestamp': parsed_data['timestamp'],
        'sensor1_x': float(processed.get('sensor1', 0)),
        'sensor2_x': float(processed.get('sensor2', 0)),
        'sensor3_x': float(processed.get('sensor3', 0)),
        'server_time': time.time() * 1000,  # Current server time in ms
        'data_points': len(data_buffer['timestamps']),
        'connected_clients': connected_clients
    }
    
    # Emit to all connected clients
    socketio.emit('sensor_data', data_packet)
    
    return jsonify({"status": "Data received", "processed": processed}), 200

def parse_sensor_data(raw_data):
    required_keys = ['sensor1', 'sensor2', 'sensor3', 'timestamp']
    if not all(key in raw_data for key in required_keys):
        return None
    
    for sensor in ['sensor1', 'sensor2', 'sensor3']:
        if not all(axis in raw_data[sensor] for axis in ['x', 'y', 'z']):
            return None
    
    return {
        'timestamp': raw_data['timestamp'],
        'sensor1': [raw_data['sensor1']['x'], raw_data['sensor1']['y'], raw_data['sensor1']['z']],
        'sensor2': [raw_data['sensor2']['x'], raw_data['sensor2']['y'], raw_data['sensor2']['z']],
        'sensor3': [raw_data['sensor3']['x'], raw_data['sensor3']['y'], raw_data['sensor3']['z']]
    }

def preprocess_data(sensor_values):
    g_values = [value / 16384.0 for value in sensor_values]
    filtered_values = [value if abs(value) <= 4.0 else 0.0 for value in g_values]
    return filtered_values

def add_to_buffer(parsed_data):
    with data_lock:
        data_buffer['timestamps'].append(parsed_data['timestamp'])
        
        for sensor in ['sensor1', 'sensor2', 'sensor3']:
            processed = preprocess_data(parsed_data[sensor])
            data_buffer[f'{sensor}_x'].append(processed[0])
            data_buffer[f'{sensor}_y'].append(processed[1])
            data_buffer[f'{sensor}_z'].append(processed[2])

def apply_pca(sensor_data):
    """Apply PCA to 3-axis data to get magnitude values"""
    if len(sensor_data) < 2:  # PCA requires at least 2 samples
        return np.zeros(len(sensor_data))
    pca_result = pca.fit_transform(sensor_data)
    return np.abs(pca_result.flatten())

def apply_ema(new_value, previous_value, alpha=ema_alpha):
    """Apply Exponential Moving Average smoothing"""
    return alpha * new_value + (1 - alpha) * previous_value

def process_sensor_data():
    """Main processing function for all 3 sensors"""
    processed_data = {}
    
    with data_lock:
        for i in range(1, 4):
            # Get recent data for this sensor
            x_data = list(data_buffer[f'sensor{i}_x'])[-50:]  # Last 50 samples
            y_data = list(data_buffer[f'sensor{i}_y'])[-50:]
            z_data = list(data_buffer[f'sensor{i}_z'])[-50:]
            
            if len(x_data) < 10:  # Not enough data
                processed_data[f'sensor{i}'] = ema_values[f'sensor{i}']
                continue
            
            # Combine into 3D array for PCA
            sensor_3d = np.column_stack((x_data, y_data, z_data))
            
            # Apply PCA to get magnitude
            pca_magnitude = apply_pca(sensor_3d)[-1]  # Get latest value
            
            # Apply EMA smoothing
            ema_values[f'sensor{i}'] = apply_ema(pca_magnitude, ema_values[f'sensor{i}'])
            processed_data[f'sensor{i}'] = ema_values[f'sensor{i}']
    
    return processed_data

# WebSocket event handlers
@socketio.on('connect')
def handle_connect():
    global connected_clients
    connected_clients += 1
    print(f'Client connected. Total clients: {connected_clients}')
    
    # Send current buffer data to newly connected client
    with data_lock:
        if len(data_buffer['timestamps']) > 0:
            # Send last 100 data points for initial chart rendering
            recent_data = {
                'type': 'initial_data',
                'timestamps': list(data_buffer['timestamps'])[-100:],
                'sensor1': list(data_buffer['sensor1_x'])[-100:],
                'sensor2': list(data_buffer['sensor2_x'])[-100:],
                'sensor3': list(data_buffer['sensor3_x'])[-100:]
            }
            emit('initial_data', recent_data)

@socketio.on('disconnect')
def handle_disconnect():
    global connected_clients
    connected_clients -= 1
    print(f'Client disconnected. Total clients: {connected_clients}')

@socketio.on('client_ready')
def handle_client_ready():
    print('Client reported ready state')
    emit('server_status', {
        'status': 'ready',
        'connected_clients': connected_clients,
        'data_points': len(data_buffer['timestamps'])
    })

@socketio.on('request_data')
def handle_data_request():
    """Send current data buffer on client request"""
    with data_lock:
        emit('bulk_data', {
            'timestamps': list(data_buffer['timestamps']),
            'sensor1': list(data_buffer['sensor1_x']),
            'sensor2': list(data_buffer['sensor2_x']),
            'sensor3': list(data_buffer['sensor3_x'])
        })

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

if __name__ == '__main__':
    print("Starting server on http://0.0.0.0:5000")
    print("Dashboard available at http://localhost:5000/dashboard")
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)