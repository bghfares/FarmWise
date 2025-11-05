import os
from dotenv import load_dotenv
from flask import Flask, request, render_template, jsonify, url_for, session
import schedule
import time
# Load environment variables from .env file
load_dotenv()
from flask_cors import CORS
from src.utils.news_scraper import AgricultureNewsScraper
from werkzeug.utils import secure_filename
import numpy as np
import pickle
from sklearn.preprocessing import MinMaxScaler
from flask import current_app
import schedule
import time
from threading import Thread

# Stocker les abonnements dans une liste (à remplacer par une base de données dans un vrai projet)
subscriptions = []

# Fonction pour envoyer des emails automatiquement
from src.email_sender import send_articles_email, send_all_news_email, handle_subscription
# Correction des importations TensorFlow
try:
    from tensorflow.keras.models import load_model
    from tensorflow.keras.utils import load_img, img_to_array
except ImportError as e:
    print(f"Erreur d'importation TensorFlow : {e}")
    raise ImportError("Assurez-vous que TensorFlow est installé correctement.")
import torch
import torch.nn as nn
from collections import OrderedDict
import json

# Load the plant disease model with compatibility workaround
models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models"))
model_path = os.path.join(models_dir, "model.h5")
try:
    model = load_model(model_path)
except:
    # Workaround for optimizer compatibility issues
    model = load_model(model_path, compile=False)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

labels = {0: 'Healthy', 1: 'Powdery', 2: 'Rust'}

# Récupérer le répertoire courant (celui de dashboard.py)
current_dir = os.path.abspath(os.path.dirname(__file__))

# Définir le dossier des templates et le dossier statique (pour les CSS)
template_dir = os.path.join(current_dir, "templates")
static_dir = os.path.join(current_dir, "css")  # Tous les fichiers statiques (css, images, etc.)

# Créer l'application Flask en spécifiant les dossiers templates et static
app = Flask(__name__, template_folder=template_dir, static_folder=static_dir)
CORS(app)

from src.api.routes import api_bp
app.register_blueprint(api_bp, url_prefix='/api')

# Définir une clé secrète pour sécuriser les sessions
app.secret_key = os.urandom(24)

# Define model paths
lstm_model_path = os.path.join(models_dir, "lstm_model.h5")
scaler_path = os.path.join(models_dir, "lstm_scaler.pkl")
ml_model_path = os.path.join(models_dir, "ml_model.pkl")
rf_model_path = os.path.join(models_dir, "random_forest_model.pkl")

plant_disease_model_path = os.path.join(models_dir, "model.h5")

model_cr_path = os.path.join(models_dir, "model_crop_rec.pkl")
sc_cr_path = os.path.join(models_dir, "standscaler_crop_rec.pkl")
mx_cr_path = os.path.join(models_dir, "minmaxscaler_crop_rec.pkl")

# Load models with compatibility workaround
def remove_time_major(config):
    if isinstance(config, dict):
        config.pop('time_major', None)
        for key, value in config.items():
            remove_time_major(value)
    elif isinstance(config, list):
        for item in config:
            remove_time_major(item)

try:
    from h5py import File
    import json
    with File(lstm_model_path, 'r') as f:
        model_config = f.attrs.get('model_config')
    if model_config:
        config_dict = json.loads(model_config.decode('utf-8'))
        remove_time_major(config_dict)
    lstm_model = load_model(lstm_model_path, compile=False)
    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
except Exception as e:
    print(f"Error loading LSTM model: {e}")
    lstm_model = None


try:
    with open(ml_model_path, 'rb') as f:
        ml_model = pickle.load(f)
except Exception as e:
    print(f"Error loading ml_model.pkl: {e}")
    print("This error is likely due to a scikit-learn version mismatch. "
          "The model was saved with scikit-learn 1.6.1 but you are loading it with an older version. "
          "Please upgrade scikit-learn to 1.6.1 or retrain the model with your current version.")
    ml_model = None

try:
    with open(rf_model_path, 'rb') as f:
        rf_model = pickle.load(f)
except Exception as e:
    print(f"Error loading random_forest_model.pkl: {e}")
    print("This error is likely due to a scikit-learn version mismatch. "
          "The model was saved with scikit-learn 1.6.1 but you are loading it with an older version. "
          "Please upgrade scikit-learn to 1.6.1 or retrain the model with your current version.")
    rf_model = None

try:
    plant_disease_model = load_model(plant_disease_model_path)
except:
    plant_disease_model = load_model(plant_disease_model_path, compile=False)
    plant_disease_model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
plant_disease_labels = {0: 'Healthy', 1: 'Powdery', 2: 'Rust'}

with open(model_cr_path, 'rb') as f:
    model_cr = pickle.load(f)
with open(sc_cr_path, 'rb') as f:
    sc_cr = pickle.load(f)
with open(mx_cr_path, 'rb') as f:
    mx_cr = pickle.load(f)

news_scraper = AgricultureNewsScraper()

@app.route('/api/news')
def get_news():
    try:
        news = news_scraper.get_cached_news()
        # Add topic_id to each article based on keyword matching from news_trends.json
        with open(os.path.join(os.path.dirname(__file__), '../../news_trends.json'), 'r', encoding='utf-8') as f:
            trends = json.load(f)
        topics = trends.get('topics', [])

        for article in news:
            article['topic_id'] = None
            summary = article.get('summary', '').lower()
            for topic in topics:
                keywords = topic.get('keywords', [])
                if any(kw.lower() in summary for kw in keywords):
                    article['topic_id'] = str(topic.get('topic'))
                    break

        response = jsonify(news)
        response.headers.add('Access-Control-Allow-Origin', '*')
        return response
    except Exception as e:
        print(f"Error getting news: {e}")
        return jsonify({"error": str(e)}), 500

from flask import redirect, url_for

@app.route('/')
def menu():
    return render_template('menu.html')

@app.route('/smart-irrigation')
def irrigation_form():
    return render_template('form.html')

@app.route('/fire-detection')
def fire_detection_page():
    return render_template('fire_detection.html')

@app.route('/fire-detection/start', methods=['POST'])
def fire_detection_start():
    from src.fire_detection import fire_detection_instance
    started = fire_detection_instance.start()
    if started:
        return jsonify({"status": "success", "message": "Fire detection started."})
    else:
        return jsonify({"status": "error", "message": "Fire detection is already running."}), 400

@app.route('/fire-detection/stop', methods=['POST'])
def fire_detection_stop():
    from src.fire_detection import fire_detection_instance
    stopped = fire_detection_instance.stop()
    if stopped:
        return jsonify({"status": "success", "message": "Fire detection stopped."})
    else:
        return jsonify({"status": "error", "message": "Fire detection is not running."}), 400

from flask import Response
import time
from src.fire_detection import fire_detection_instance

@app.route('/fire-detection/status', methods=['GET'])
def fire_detection_status():
    status = fire_detection_instance.status()
    return jsonify(status)

@app.route('/fire-detection/video_feed')
def fire_detection_video_feed():
    def generate():
        while True:
            with fire_detection_instance.frame_lock:
                frame = fire_detection_instance.latest_frame
            if frame is None:
                time.sleep(0.1)
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.05)  # ~20 fps

    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get all form values
        soil_moisture = float(request.form['soil_moisture'])
        temperature = float(request.form['temperature'])
        ph_level = float(request.form['ph_level'])
        soil_humidity = float(request.form['soil_humidity'])
        air_temperature = float(request.form['air_temperature'])
        wind_speed = float(request.form['wind_speed'])
        solar_radiation = float(request.form['solar_radiation'])

        # Validation
        validations = [
            (0 <= soil_moisture <= 100, "Soil moisture must be between 0 and 100%"),
            (-50 <= temperature <= 100, "Temperature must be between -50°C and 100°C"),
            (0 <= ph_level <= 14, "pH level must be between 0 and 14"),
            (0 <= soil_humidity <= 100, "Soil humidity must be between 0 and 100%"),
            (-50 <= air_temperature <= 100, "Air temperature must be between -50°C and 100°C"),
            (0 <= wind_speed <= 200, "Wind speed must be between 0 and 200 km/h"),
            (0 <= solar_radiation <= 1500, "Solar radiation must be between 0 and 1500 W/m²")
        ]

        for valid, error_msg in validations:
            if not valid:
                return render_template('result.html', result={"error": error_msg})

        # Create input array with all features
        input_features = np.array([[
            soil_moisture,
            temperature,
            soil_humidity,
            ph_level,
            air_temperature,
            wind_speed,
            solar_radiation,
            25,             # Vapor Pressure (default)
            101.3,          # Atmospheric Pressure (default)
            7.5,            # Soil Conductivity (default)
            200,            # PAR (default)
            80,             # Leaf Wetness (default)
            50,             # Canopy Temperature (default)
            ph_level        # pH Level (duplicate for compatibility)
        ]])
        
        # Scale features like in the notebook
        scaler = MinMaxScaler((-1,1))
        scaled_features = scaler.fit_transform(input_features)
        
        # Predict with Random Forest
        prediction = rf_model.predict(scaled_features)[0]
        
        return render_template('result.html', result={"need_irrigation": int(prediction)})

    except Exception as e:
        print("Erreur serveur :", e)
        return render_template('result.html', result={"error": "Une erreur est survenue. Veuillez vérifier les données saisies."})

@app.route('/crop-recommendation')
def crop_recommendation():
    return render_template("crop_recommendation.html")

@app.route("/crop-recommend", methods=['POST'])
def crop_predict():
    N = request.form['Nitrogen']
    P = request.form['Phosphorus']
    K = request.form['Potassium']
    temp = request.form['Temperature']
    humidity = request.form['Humidity']
    ph = request.form['pH']
    rainfall = request.form['Rainfall']

    feature_list = [N, P, K, temp, humidity, ph, rainfall]
    single_pred = np.array(feature_list).reshape(1, -1)

    mx_features = mx_cr.transform(single_pred)
    sc_mx_features = sc_cr.transform(mx_features)
    prediction = model_cr.predict(sc_mx_features)

    crop_dict = {1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya", 7: "Orange",
                 8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
                 14: "Pomegranate", 15: "Lentil", 16: "Blackgram", 17: "Mungbean", 18: "Mothbeans",
                 19: "Pigeonpeas", 20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"}

    if prediction[0] in crop_dict:
        crop = crop_dict[prediction[0]]
        result = {"crop": crop, "need_irrigation": 0}
    else:
        result = {"crop": "Unknown", "need_irrigation": 0}

    return render_template('result.html', result=result)

import pandas as pd
import torch
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np
from . import CNN

# Load disease and supplement info CSVs
disease_info = pd.read_csv(os.path.join(os.path.dirname(__file__), '../../disease_fertilizer/disease_info.csv'), encoding='latin-1')
#supplement_info = pd.read_csv(os.path.join(os.path.dirname(__file__), '../../disease_fertilizer/supplement_info.csv'), encoding='latin-1')

# Load CNN model
cnn_model = CNN.CNN(38)
cnn_model.load_state_dict(torch.load(os.path.join(os.path.dirname(__file__), '../../disease_fertilizer/Plant_Disease.pth'), map_location=torch.device('cpu')))
cnn_model.eval()

def predict_disease(image_path):
    image = Image.open(image_path)
    image = image.resize((224, 224), Image.Resampling.NEAREST)
    input_data = TF.to_tensor(image)
    input_data = input_data.view(-1, 3, 224, 224)
    output = cnn_model(input_data)
    output = output.detach().numpy()
    index = np.argmax(output)
    return index

@app.route('/plant-disease')
def plant_disease():
    return render_template("plant_disease.html")

@app.route('/plant-disease/predict', methods=['POST'])
def plant_disease_predict():
    if 'file' not in request.files:
        return "No file uploaded", 400

    f = request.files['file']
    basepath = os.path.dirname(__file__)
    upload_folder = os.path.join(basepath, 'uploads')
    if not os.path.exists(upload_folder):
        os.makedirs(upload_folder)
    file_path = os.path.join(upload_folder, secure_filename(f.filename))
    f.save(file_path)

    pred_index = predict_disease(file_path)

    title = disease_info['disease_name'][pred_index]
    description = disease_info['description'][pred_index]
    prevent = disease_info['Possible Steps'][pred_index]
    image_url = disease_info['image_url'][pred_index]
    #supplement_name = supplement_info['supplement name'][pred_index]
    #supplement_image_url = supplement_info['supplement image'][pred_index]
    #supplement_buy_link = supplement_info['buy link'][pred_index]

    result = {
        "title": title,
        "description": description,
        "prevent": prevent,
        "image_url": image_url,
       # "supplement_name": supplement_name,
        #"supplement_image_url": supplement_image_url,
        #"supplement_buy_link": supplement_buy_link
    }

    return render_template('plant_disease.html', result=result)

import os
import cv2
import torch
import numpy as np
from flask import send_from_directory
import collections
import rasterio
from rasterio.plot import show
from rasterio.windows import Window

# Utility function to create patches (from scripts/2_preprocess.py)
def create_patches(image, patch_size=64):
    patches = []
    h, w = image.shape
    for i in range(0, h - patch_size, patch_size):
        for j in range(0, w - patch_size, patch_size):
            patch = image[i:i+patch_size, j+j+patch_size]
            patch = cv2.resize(patch, (patch_size, patch_size))
            patches.append(patch)
    return np.array(patches)

# Function to load and process NDVI data
def load_ndvi_data(ndvi_path):
    try:
        with rasterio.open(ndvi_path) as src:
            ndvi_data = src.read(1)  # Read the first band
            profile = src.profile
        return ndvi_data, profile
    except Exception as e:
        raise ValueError(f"Failed to load NDVI data: {str(e)}")

# Function to save the processed map as GeoTIFF
def save_geotiff(output_path, data, profile):
    try:
        profile.update(dtype=rasterio.uint8, count=1)
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(data, 1)
    except Exception as e:
        raise ValueError(f"Failed to save GeoTIFF: {str(e)}")

# Route to display crop health map page
@app.route('/crop-health-map')
def crop_health_map():
    # Utilisation du chemin correct pour l'image dans le dossier static/images
    health_map_url = url_for('static', filename='images/health_map.png')
    return render_template('crop_health_map.html', health_map_url=health_map_url)

# Route to trigger prediction and generate health map
@app.route('/crop-health-map/predict', methods=['GET', 'POST'])
def crop_health_map_predict():
    try:
        print("Début de la prédiction de la carte de santé des cultures")
        # Get paths
        model_path = os.path.abspath(os.path.join(current_dir, "../../models/cnn_crop_health.pth"))
        ndvi_path = os.path.abspath(os.path.join(current_dir, "../../data/NDVI_SidiBouzid_2023.tif"))
        output_path = os.path.abspath(os.path.join(current_dir, "static/images/health_map.tif"))

        print(f"Chemin du modèle : {model_path}")
        print(f"Chemin du fichier NDVI : {ndvi_path}")
        print(f"Chemin de sortie : {output_path}")

        # Verify files
        if not os.path.exists(model_path):
            print("Erreur : fichier modèle introuvable")
            return jsonify({
                'status': 'error',
                'message': f"Model file not found at {model_path}",
                'details': "Please ensure the model file exists in the models directory"
            }), 404

        if not os.path.exists(ndvi_path):
            print("Erreur : fichier NDVI introuvable")
            return jsonify({
                'status': 'error',
                'message': f"NDVI image not found at {ndvi_path}",
                'details': "Please ensure the NDVI image exists in the data directory"
            }), 404

        # Load model
        print("Chargement du modèle...")
        model = load_crop_health_model(model_path)
        print("Modèle chargé avec succès")

        # Load and process NDVI data
        print("Chargement des données NDVI...")
        ndvi_data, profile = load_ndvi_data(ndvi_path)
        print("Données NDVI chargées avec succès")

        # Create and predict patches
        print("Création des patches et prédiction...")
        patches = create_patches(ndvi_data)
        predictions = []
        for patch in patches:
            patch_tensor = torch.tensor(patch, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            with torch.no_grad():
                output = model(patch_tensor)
                predictions.append(torch.argmax(output).item())

        print("Prédictions terminées")

        # Reconstruct prediction map
        print("Reconstruction de la carte de prédiction...")
        height, width = ndvi_data.shape
        pred_map = np.zeros((height, width), dtype=np.uint8)
        idx = 0
        patch_size = 64
        for i in range(0, height - patch_size, patch_size):
            for j in range(0, width - patch_size, patch_size):
                pred_map[i:i+patch_size, j+j+patch_size] = predictions[idx] * 255
                idx += 1

        print("Carte de prédiction reconstruite")

        # Save prediction map as GeoTIFF
        print("Sauvegarde de la carte de prédiction...")
        save_geotiff(output_path, pred_map, profile)
        print("Carte de prédiction sauvegardée avec succès")

        return jsonify({
            'status': 'success',
            'map_url': url_for('static', filename='images/health_map.tif')
        })

    except Exception as e:
        print(f"Erreur lors de la prédiction : {str(e)}")
        current_app.logger.error(f"Prediction error: {str(e)}", exc_info=True)
        return jsonify({
            'status': 'error',
            'message': "Internal server error",
            'details': str(e)
        }), 500

# Update the model loading part
def load_crop_health_model(model_path):
    try:
        # Ajuster l'architecture pour correspondre aux dimensions des poids sauvegardés
        model = nn.Sequential(OrderedDict([
            ('conv1', nn.Conv2d(1, 32, kernel_size=3, stride=1, padding=1)),
            ('relu1', nn.ReLU()),
            ('pool1', nn.MaxPool2d(kernel_size=2, stride=2)),
            ('conv2', nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1)),
            ('relu2', nn.ReLU()),
            ('pool2', nn.MaxPool2d(kernel_size=2, stride=2)),
            ('flatten', nn.Flatten()),
            ('fc1', nn.Linear(64 * 64 * 4, 128)),
            ('relu3', nn.ReLU()),
            ('fc2', nn.Linear(128, 2))
        ]))
        state_dict = torch.load(model_path, map_location='cpu')
        model.load_state_dict(state_dict)
        model.eval()
        return model
    except RuntimeError as e:
        raise RuntimeError(f"Failed to load model with adjusted architecture: {str(e)}")

from src.utils.news_trends import generate_news_trends as generate_news_trends_util

def generate_news_trends():
    try:
        trends = generate_news_trends_util(news_scraper=news_scraper)  # Ensure news_scraper argument is passed explicitly
        return trends
    except Exception as e:
        print(f"Error generating news trends: {e}")
        return {"topics": []}

@app.route('/api/news-trends', methods=['GET'])
def analyze_news_trends():
    trends = generate_news_trends()
    if not trends["topics"]:
        return jsonify({"error": "No topics found."}), 404
    return jsonify(trends)

@app.route('/news-trends')
def news_trends_page():
    return render_template('news_trends.html')

from flask import session

# Ajouter une route pour gérer les favoris
@app.route('/api/favorites', methods=['POST', 'GET'])
def manage_favorites():
    if 'favorites' not in session:
        session['favorites'] = []

    if request.method == 'POST':
        topic_id = request.json.get('topic_id')
        if topic_id not in session['favorites']:
            session['favorites'].append(topic_id)
        return jsonify({"message": "Topic added to favorites.", "favorites": session['favorites']})

    return jsonify({"favorites": session['favorites']})

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from src.email_sender import send_email

# Utilisation de variables d'environnement pour les informations sensibles
import os
SENDER_EMAIL = os.getenv('SENDER_EMAIL', 'default_email@example.com')
SENDER_PASSWORD = os.getenv('SENDER_PASSWORD', 'default_password')

# Validation des emails
import threading

from src.email_sender import handle_subscription

from src.utils.news_trends import generate_news_trends as generate_news_trends_util
import json

# lorsque je vais faire une clique sur bouton s'abonner , un email doit s'envoyer à l utilisateur avec les mots clés du sujet choisi et un autre email de confirmation sans mots clés
@app.route('/api/send-email', methods=['POST'])
def send_email_api():   
    data = request.json
    email = data.get('email')
    topic_id = data.get('topic_id')

    print(f"Received email request: email={email}, topic_id={topic_id}")

    if not email:
        return jsonify({"error": "Email is required."}), 400

    # Simple email format validation (basic regex)
    import re
    email_regex = r"[^@]+@[^@]+\.[^@]+"
    if not re.match(email_regex, email):
        return jsonify({"error": "Invalid email address."}), 400

    keywords = []
    found_topic = False
    if topic_id is not None:
        try:
            trends = generate_news_trends_util(news_scraper)
            topics = trends.get("topics", [])
            print(f"[DEBUG] Available topics: {[t['topic'] for t in topics]}")
            topic = next((t for t in topics if str(t["topic"]) == str(topic_id)), None)
            if topic:
                keywords = topic.get("keywords", [])
                found_topic = True
            if not found_topic:
                print(f"❌ Aucun sujet trouvé pour topic_id={topic_id}")
                return jsonify({"error": f"Topic id {topic_id} not found."}), 400
        except Exception as e:
            print(f"Error extracting keywords: {e}")
            return jsonify({"error": "Error extracting keywords."}), 500

    # Utilisation de variables d'environnement pour les informations sensibles
    sender_email = os.getenv('SENDER_EMAIL', 'default_email@example.com')
    sender_password = os.getenv('SENDER_PASSWORD', 'default_password')

    # Validation des emails
    import threading

    # Utilisation de threading pour envoyer l'email de manière asynchrone
    threading.Thread(target=send_email, args=(email, topic_id, keywords, sender_email, sender_password)).start()

    return jsonify({"message": "Email sent successfully.", "keywords": keywords})

@app.route('/api/subscribe', methods=['POST'])
def subscribe_to_topic():
    data = request.json
    email = data.get('email')
    topic_id = data.get('topic_id')

    print(f"Received subscription request: email={email}, topic_id={topic_id}")

    if not email:
        return jsonify({"error": "Email is required."}), 400

    # Simple email format validation (basic regex)
    import re
    email_regex = r"[^@]+@[^@]+\.[^@]+"
    if not re.match(email_regex, email):
        return jsonify({"error": "Invalid email address."}), 400

    keywords = []
    found_topic = False
    if topic_id is not None:
        try:
            trends = generate_news_trends_util(news_scraper)
            topics = trends.get("topics", [])
            print(f"[DEBUG] Available topics: {[t['topic'] for t in topics]}")
            topic = next((t for t in topics if str(t["topic"]) == str(topic_id)), None)
            if topic:
                keywords = topic.get("keywords", [])
                # Remove common stopwords from keywords to improve filtering
                stopwords = set([ 'agriculture', 'farmer', 'farmers', 'crop', 'crops', 'food', 'produce', 'land', 'plant',
                    "le", "la", "les", "de", "des", "du", "un", "une", "et", "à", "en", "pour", "dans", "sur",
                    "avec", "par", "au", "aux", "ce", "ces", "se", "qui", "que", "qui", "ne", "pas", "plus",
                    "ou", "mais", "donc", "or", "ni", "car", "a", "sont", "est", "être", "avoir", "il", "elle",
                    "ils", "elles", "nous", "vous", "je", "tu", "mon", "ton", "son", "notre", "votre", "leur"
                ])
                keywords = [kw for kw in keywords if kw.lower() not in stopwords]
                found_topic = True
            if not found_topic:
                print(f"❌ Aucun sujet trouvé pour topic_id={topic_id}")
                return jsonify({"error": f"Topic id {topic_id} not found."}), 400
        except Exception as e:
            print(f"Error extracting keywords: {e}")
            return jsonify({"error": "Error extracting keywords."}), 500

    global subscriptions
    subscriptions.append({
        "email": email,
        "topic_id": topic_id,
        "keywords": keywords
    })
    with open(SUBSCRIPTIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump(subscriptions, f, indent=2)

    print("✅ Subscription added:", {"email": email, "topic_id": topic_id, "keywords": keywords})

    # Delegate email sending to handle_subscription with 2 minutes delay
    handle_subscription(email, topic_id, news_scraper)

    return jsonify({"message": "Subscription successful with extracted keywords.", "keywords": keywords})

@app.route('/api/subscribe-all', methods=['POST'])
def subscribe_all_news():
    data = request.json
    email = data.get('email')

    print(f"Received subscribe-all request: email={email}")

    if not email:
        return jsonify({"error": "Email is required."}), 400

    # Simple email format validation (basic regex)
    import re
    email_regex = r"[^@]+@[^@]+\.[^@]+"
    if not re.match(email_regex, email):
        return jsonify({"error": "Invalid email address."}), 400

    # Send confirmation email without keywords
    try:
        send_confirmation_email(email)
    except Exception as e:
        print(f"Error sending confirmation email: {e}")

    # Send all news email immediately
    try:
        send_all_news_email(email)
        return jsonify({"message": "All news email sent successfully."})
    except Exception as e:
        print(f"Error sending all news email: {e}")
        return jsonify({"error": "Failed to send all news email."}), 500

@app.route('/manage-trends')
def manage_trends_page():
    return render_template('manage_trends.html')

@app.route('/api/test-email', methods=['POST'])
def send_test_email():
    email = request.json.get('email')
    topic_id = request.json.get('topic_id')

    if not email or not topic_id:
        return jsonify({"error": "Email and topic ID are required."}), 400

    try:
        # Charger les données des tendances
        with open(news_scraper.cache_file, 'r', encoding='utf-8') as f:
            news = json.load(f)

        # Charger les topics avec mots-clés
        vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
        articles = [item.get('summary', '') for item in news if item.get('summary')]
        tfidf_matrix = vectorizer.fit_transform(articles)
        lda = LatentDirichletAllocation(n_components=5, random_state=42)
        lda.fit(tfidf_matrix)
        topics = []
        for idx, topic in enumerate(lda.components_):
            top_words = [vectorizer.get_feature_names_out()[i] for i in topic.argsort()[-10:]]
            topics.append({
                "topic": idx + 1,
                "keywords": top_words
            })

        # Trouver les mots-clés du topic demandé
        topic_keywords = []
        for t in topics:
            if str(t["topic"]) == str(topic_id):
                topic_keywords = t["keywords"]
                break

        # Récupérer les articles associés au sujet avec les vrais mots-clés
        filtered_articles = [
            article for article in news
            if any(word in article['summary'] for word in topic_keywords)
        ]

        # Construire le contenu de l'email
        body = f"Voici les articles associés au sujet {topic_id} :\n\n"
        for article in filtered_articles:
            body += f"- {article['title']} ({article['link']})\n"

        sender_email = "aziz.msekni1@gmail.com"
        # Remarque : Utilisez un mot de passe spécifique à l'application pour Gmail.
        # Configurez cela dans votre compte Google : https://myaccount.google.com/security
        sender_password = "ajda ukxy nhks yksz"
        subject = f"Articles liés au sujet {topic_id}"

        msg = MIMEMultipart()
        msg['From'] = sender_email
        msg['To'] = email
        msg['Subject'] = subject
        msg.attach(MIMEText(body, 'plain'))

        server = smtplib.SMTP('smtp.gmail.com', 587)
        server.starttls()
        server.login(sender_email, sender_password)
        server.send_message(msg)
        server.quit()

        return jsonify({"message": "Test email sent successfully."})
    except Exception as e:
        print("Erreur lors de l'envoi de l'email :", e)
        return jsonify({"error": "Failed to send test email."}), 500




def send_automatic_emails():
    for subscription in subscriptions:
        email = subscription['email']
        topic_id = subscription['topic_id']

        try:
            send_articles_email(email, topic_id)
            print(f"Email envoyé à {email} pour le sujet {topic_id}.")
        except Exception as e:
            print(f"Erreur lors de l'envoi de l'email à {email} : {e}")

# Planifier l'envoi des emails toutes les 2 minutes
# schedule.every(2).minutes.do(send_automatic_emails)
schedule.every(36).hours.do(send_automatic_emails)

def schedule_based_on_keywords():
    for subscription in subscriptions:
        email = subscription['email']
        topic_id = subscription['topic_id']
        keywords = subscription['keywords']

        try:
            with open(news_scraper.cache_file, 'r', encoding='utf-8') as f:
                news = json.load(f)

            filtered_articles = [
                article for article in news
                if any(keyword in article['summary'] for keyword in keywords)
            ]

            if filtered_articles:
                send_articles_email(email, topic_id)
                print(f"Email envoyé à {email} pour le sujet {topic_id} avec des articles pertinents.")
            else:
                print(f"Aucun article pertinent trouvé pour {email} et le sujet {topic_id}.")

        except Exception as e:
            print(f"Erreur lors de la vérification des articles pour {email} : {e}")

# Planifier la vérification des articles toutes les 5 minutes
schedule.every(225).minutes.do(schedule_based_on_keywords)

def run_scheduler():
    while True:
        schedule.run_pending()
        time.sleep(1)

# Lancer le planificateur dans un thread séparé
scheduler_thread = Thread(target=run_scheduler)
scheduler_thread.daemon = True
scheduler_thread.start()

import json

# Enregistrer les abonnements dans un fichier JSON
SUBSCRIPTIONS_FILE = "subscriptions.json"

# Charger les abonnements depuis le fichier JSON
try:
    with open(SUBSCRIPTIONS_FILE, 'r', encoding='utf-8') as f:
        subscriptions = json.load(f)
except FileNotFoundError:
    subscriptions = []

@app.route('/api/clear-subscriptions', methods=['POST'])
def clear_subscriptions_api():
    global subscriptions
    subscriptions = []
    with open(SUBSCRIPTIONS_FILE, 'w', encoding='utf-8') as f:
        json.dump([], f, indent=2)
    print("✅ Subscriptions cleared via API.")
    return jsonify({"message": "Subscriptions cleared successfully."})

# Function to detect anomalies in NDVI data
def detect_anomalies(ndvi_data, threshold=0.2):
    try:
        # Calculate the mean and standard deviation of NDVI values
        mean_ndvi = np.mean(ndvi_data)
        std_ndvi = np.std(ndvi_data)

        # Identify anomalies as values deviating significantly from the mean
        anomalies = np.abs(ndvi_data - mean_ndvi) > (threshold * std_ndvi)

        # Return a binary map of anomalies (1 for anomaly, 0 for normal)
        return anomalies.astype(np.uint8) * 255
    except Exception as e:
        raise ValueError(f"Failed to detect anomalies: {str(e)}")

# Route to trigger anomaly detection and generate anomaly map
@app.route('/ndvi-anomalies', methods=['GET', 'POST'])
def ndvi_anomalies():
    try:
        print("Début de la détection des anomalies NDVI")

        # Get paths
        ndvi_path = os.path.abspath(os.path.join(current_dir, "../../data/NDVI_SidiBouzid_2023.tif"))
        output_path = os.path.abspath(os.path.join(current_dir, "static/images/ndvi_anomalies.tif"))

        print(f"Chemin du fichier NDVI : {ndvi_path}")
        print(f"Chemin de sortie : {output_path}")

        # Verify NDVI file
        if not os.path.exists(ndvi_path):
            print("Erreur : fichier NDVI introuvable")
            return jsonify({
                'status': 'error',
                'message': f"NDVI image not found at {ndvi_path}",
                'details': "Please ensure the NDVI image exists in the data directory"
            }), 404

        # Load and process NDVI data
        print("Chargement des données NDVI...")
        ndvi_data, profile = load_ndvi_data(ndvi_path)
        print("Données NDVI chargées avec succès")

        # Detect anomalies
        print("Détection des anomalies...")
        anomaly_map = detect_anomalies(ndvi_data)
        print("Anomalies détectées avec succès")

        # Save anomaly map as GeoTIFF
        print("Sauvegarde de la carte des anomalies...")
        save_geotiff(output_path, anomaly_map, profile)
        print("Carte des anomalies sauvegardée avec succès")

        return render_template('ndvi_anomalies.html', anomaly_map_url=url_for('static', filename='images/ndvi_anomalies.tif'))

    except Exception as e:
        print(f"Erreur lors de la détection des anomalies : {str(e)}")
        current_app.logger.error(f"Anomaly detection error: {str(e)}", exc_info=True)
        return jsonify({
            'status': 'error',
            'message': "Internal server error",
            'details': str(e)
        }), 500

@app.route('/cesium-map')
def cesium_map():
    cesium_token = os.getenv('CESIUM_TOKEN')
    return render_template('cesium_map.html', cesium_token=cesium_token)

@app.route('/get-ndvi-data', methods=['POST'])
def get_ndvi_data():
    data = request.json
    latitude = data.get('latitude')
    longitude = data.get('longitude')

    print(f"Requête reçue avec latitude: {latitude}, longitude: {longitude}")

    try:
        # Charger les données NDVI pour toute la Tunisie
        ndvi_path = os.path.abspath(os.path.join(current_dir, "../../data/NDVI_Tunisia_2024.tif"))
        if not os.path.exists(ndvi_path):
            print("Erreur : Le fichier NDVI pour la Tunisie est introuvable.")
            return jsonify({"error": "Le fichier NDVI pour la Tunisie est introuvable."}), 404

        with rasterio.open(ndvi_path) as src:
            print("Fichier NDVI chargé avec succès.")

            # Convertir les coordonnées latitude/longitude en indices de pixel
            try:
                row, col = src.index(longitude, latitude)
                print(f"Indices calculés : row={row}, col={col}")
                ndvi_value = src.read(1)[row, col]
                print(f"Valeur NDVI récupérée : {ndvi_value}")
            except IndexError:
                print("Erreur : Les coordonnées sont en dehors de la zone couverte.")
                return jsonify({"error": "Les coordonnées sélectionnées sont en dehors de la zone couverte par le fichier NDVI."}), 400

        # Détecter les anomalies (exemple simple)
        threshold = 0.2  # Seuil NDVI pour détecter les anomalies
        anomalies = "Aucune anomalie" if ndvi_value > threshold else "Anomalie détectée"
        print(f"Seuil NDVI : {threshold}, Anomalies détectées : {anomalies}")

        return jsonify({"latitude": latitude, "longitude": longitude, "ndvi_value": ndvi_value, "anomalies": anomalies})
    except Exception as e:
        print(f"Erreur interne : {str(e)}")
        return jsonify({"error": f"Erreur interne : {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)
