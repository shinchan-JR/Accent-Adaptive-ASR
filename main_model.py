import whisper
import librosa
import numpy as np
import joblib
from tensorflow.keras.models import load_model
from transformers import pipeline
from textblob import TextBlob

############################
# LOAD ACCENT MODEL
############################

accent_model = load_model("accent_model_nn.h5")

scaler = joblib.load("scaler.pkl")

encoder = joblib.load("label_encoder.pkl")


############################
# FUNCTION
############################

def predict_from_audio(file_path):

    audio, sr = librosa.load(file_path, sr=16000)

    audio, _ = librosa.effects.trim(audio)

    audio = audio / (np.max(np.abs(audio)) + 1e-6)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=16000,
        n_mfcc=13
    )

    mfcc_mean = np.mean(mfcc.T, axis=0)

    mfcc_scaled = scaler.transform(
        mfcc_mean.reshape(1,-1)
    )

    accent_pred = accent_model.predict(mfcc_scaled)

    accent_label = encoder.inverse_transform(
        [np.argmax(accent_pred)]
    )[0]


    ############################
    # LOAD ASR MODEL DYNAMICALLY
    ############################

    if accent_label == "hindi_english":

        asr_model = pipeline(
            "automatic-speech-recognition",
            model="facebook/wav2vec2-base-960h"
        )

        result = asr_model(file_path)

        text = result["text"]

    else:

        asr_model = whisper.load_model("base")

        result = asr_model.transcribe(file_path)

        text = result["text"]


    ############################
    # TECHNICAL WORD CORRECTION
    ############################

    corrected_text = str(
        TextBlob(text).correct()
    )

    return accent_label, text, corrected_text