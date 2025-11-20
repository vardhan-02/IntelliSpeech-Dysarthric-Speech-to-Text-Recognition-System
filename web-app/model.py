# model.py
import torch
import soundfile as sf

# ----------------------------
# Load Whisper model offline
# ----------------------------
MODEL_NAME = "base"  # or "tiny", "small", etc. (match your .pth)
WEIGHTS_PATH = "base_model.pth"

# 1. Initialize model architecture
model = load_model(MODEL_NAME)

# 2. Load local weights
state_dict = torch.load(WEIGHTS_PATH, map_location=torch.device('cpu'))
model.load_state_dict(state_dict)
model.eval()

def predict_audio(file_path):
    # Read audio file
    audio_input, samplerate = sf.read(file_path)

    # Ensure 16 kHz sample rate (Whisper expects this)
    if samplerate != 16000:
        import librosa
        audio_input = librosa.resample(audio_input, orig_sr=samplerate, target_sr=16000)
        samplerate = 16000

    # Convert numpy audio to torch tensor
    audio = torch.tensor(audio_input).float()

    # Get transcription (no internet needed)
    result = model.transcribe(audio)
    return result["text"]
