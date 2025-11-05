@app.route('/css/images/health_map.png')
def serve_health_map():
    image_path = os.path.join(app.config['STATIC_FOLDER'], 'images', 'health_map.png')
    if not os.path.exists(image_path):
        abort(404)
    return send_from_directory(os.path.dirname(image_path), os.path.basename(image_path)) 