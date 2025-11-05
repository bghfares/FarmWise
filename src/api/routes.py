from flask import current_app, jsonify, Blueprint, request
import os
from src.model_loader import load_crop_health_model
from src.fire_detection import fire_detection_instance

api_bp = Blueprint('api', __name__)

@api_bp.route('/crop-health-map/predict')
def crop_health_map_predict():
    try:
        model_path = os.path.join(current_app.config['MODEL_FOLDER'], 'cnn_crop_health.pth')
        ndvi_path = os.path.join(current_app.config['DATA_FOLDER'], 'NDVI_SidiBouzid_2023.tif')
        output_path = os.path.join(current_app.config['STATIC_FOLDER'], 'images', 'health_map.png')
        
        # Ensure output directory exists
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        model = load_crop_health_model(model_path)
        # ... rest of prediction code ...
        
        return jsonify({'status': 'success', 'map_url': '/css/images/health_map.png'})
    except Exception as e:
        current_app.logger.error(f"Error in crop_health_map_predict: {str(e)}")
        return jsonify({'status': 'error', 'message': str(e)}), 500

# Fire detection API endpoints
@api_bp.route('/fire-detection/start', methods=['POST'])
def start_fire_detection():
    video_source = request.json.get('video_source', 0)
    started = fire_detection_instance.start(video_source)
    if started:
        return jsonify({"status": "success", "message": "Fire detection started."})
    else:
        return jsonify({"status": "error", "message": "Fire detection is already running."}), 400

@api_bp.route('/fire-detection/stop', methods=['POST'])
def stop_fire_detection():
    stopped = fire_detection_instance.stop()
    if stopped:
        return jsonify({"status": "success", "message": "Fire detection stopped."})
    else:
        return jsonify({"status": "error", "message": "Fire detection is not running."}), 400

@api_bp.route('/fire-detection/status', methods=['GET'])
def fire_detection_status():
    status = fire_detection_instance.status()
    return jsonify(status)
