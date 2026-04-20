from transformers import pipeline
import warnings

# Suppress standard Hugging Face warnings for a cleaner console output
warnings.filterwarnings("ignore")

print("Loading local models into the GPU...")

# 1. Load the Dimensional Model from local storage
dim_classifier = pipeline(
    "audio-classification",
    model="./local_emotion_models/dimensional_model",
    device=0 
)

# 2. Load the Categorical Model from local storage
cat_classifier = pipeline(
    "audio-classification",
    model="./local_emotion_models/categorical_model",
    device=0 
)

print("Models loaded successfully!\n")

def analyze_emotional_profile(file_path):
    print(f"Analyzing audio: {file_path}")
    
    try:
        # Run the audio through both models
        dim_results = dim_classifier(file_path)
        cat_results = cat_classifier(file_path)
        
        # Extract the highest-scoring categorical emotion
        top_emotion = cat_results[0]['label']
        emotion_confidence = cat_results[0]['score']
        
        # Restructure dimensional results for easier access
        dimensions = {item['label']: item['score'] for item in dim_results}
        
        # Display the unified profile
        print("\n" + "="*45)
        print("         UNIFIED EMOTIONAL PROFILE")
        print("="*45)
        print(f"Primary Emotion: {top_emotion.capitalize()} ({emotion_confidence:.1%} confidence)")
        print("-" * 45)
        print(f"Valence (Positivity):  {dimensions.get('Valence', 0):.3f}  [- Negative | + Positive]")
        print(f"Arousal (Energy):      {dimensions.get('Arousal', 0):.3f}  [- Calm     | + Excited ]")
        print(f"Dominance (Control):   {dimensions.get('Dominance', 0):.3f}  [- Weak     | + Strong  ]")
        print("="*45 + "\n")
        
    except Exception as e:
        print(f"Error analyzing audio: {e}")
        print("Ensure your audio file exists and is in a compatible format (like 16kHz .wav).")

if __name__ == "__main__":
    # Point directly to your 23-second test file
    test_audio = "test.wav" 
    
    print(f"Starting analysis for: {test_audio}")
    analyze_emotional_profile(test_audio)
