from transformers import pipeline

print("Loading model...")

classifier = pipeline(
    "audio-classification",
    model="audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim",
    device=0  # GPU
)

print("Model loaded successfully!")
