# app.py
from flask import Flask, render_template, request, jsonify, send_file, after_this_request
from werkzeug.utils import secure_filename
from model import predict_audio
import os
import uuid
from gtts import gTTS

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'audio' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['audio']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    # Use a secure, unique filename
    filename = secure_filename(file.filename)
    unique_filename = f"{uuid.uuid4()}_{filename}"
    file_path = os.path.join(UPLOAD_FOLDER, unique_filename)
    
    file.save(file_path)

    try:
        transcription = predict_audio(file_path)
    finally:
        # Ensure the uploaded file is deleted after processing
        os.remove(file_path)

    # Return the result as JSON
    return jsonify({'transcription': transcription})

@app.route('/synthesize', methods=['POST'])
def synthesize():
    data = request.get_json()
    text = data.get('text')
    
    if not text:
        return jsonify({'error': 'No text provided'}), 400

    # Generate a unique path for the temporary audio file
    output_filename = f"tts_{uuid.uuid4()}.mp3"
    output_path = os.path.join(UPLOAD_FOLDER, output_filename)

    try:
        # Create the TTS audio file
        tts = gTTS(text=text, lang='en')
        tts.save(output_path)

        # Use after_this_request to delete the file after sending it
        @after_this_request
        def cleanup(response):
            try:
                os.remove(output_path)
            except Exception as error:
                app.logger.error("Error removing temporary file %s", error)
            return response

        # Send the audio file to the user
        return send_file(output_path, mimetype='audio/mpeg')

    except Exception as e:
        print(f"TTS Error: {e}")
        return jsonify({'error': 'Failed to generate audio'}), 500

if __name__ == '__main__':
    app.run(debug=True)

