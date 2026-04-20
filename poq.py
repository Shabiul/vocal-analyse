from transformers import pipeline
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

print("Loading local models into the GPU...")

# Load Dimensional Model
dim_classifier = pipeline(
    "audio-classification",
    model="/mnt/d/local_emotion_models/dimensional_model",
    device=0
)

# Load Categorical Model
cat_classifier = pipeline(
    "audio-classification",
    model="/mnt/d/local_emotion_models/categorical_model",
    device=0
)

print("Models loaded successfully!\n")


def analyze_emotional_profile(file_path):
    print(f"Analyzing audio: {file_path}")

    try:
        # Run both models
        dim_results = dim_classifier(file_path)
        cat_results = cat_classifier(file_path)

        # Get top categorical emotion
        top_emotion = cat_results[0]['label']
        confidence = cat_results[0]['score']

        # Convert dimensional output
        dimensions = {item['label']: item['score'] for item in dim_results}

        # Print results
        print("\n" + "="*45)
        print("         UNIFIED EMOTIONAL PROFILE")
        print("="*45)

        print(f"Primary Emotion: {top_emotion.capitalize()} ({confidence:.1%} confidence)")
        print("-" * 45)

        print(f"Valence (Positivity):  {dimensions.get('valence', 0):.3f}")
        print(f"Arousal (Energy):      {dimensions.get('arousal', 0):.3f}")
        print(f"Dominance (Control):   {dimensions.get('dominance', 0):.3f}")

        print("="*45 + "\n")

        # Debug (optional)
        print("Raw Categorical:", cat_results)
        print("Raw Dimensional:", dim_results)

    except Exception as e:
        print(f"Error analyzing audio: {e}")
        print("Check file path and format (use 16kHz .wav)")


if __name__ == "__main__":
    # 🔥 UPDATE THIS PATH IF NEEDED
    test_audio = "/mnt/d/test_fixed1.wav"

    analyze_emotional_profile(test_audio)
