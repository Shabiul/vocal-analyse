# Vocal-Analyse: Real-Time Multimodal Emotion Intelligence

A real-time speech emotion and behavioral intelligence engine that combines acoustic analysis with speech-to-text understanding. This project captures live microphone input and processes it through a two-tier inference pipeline to provide deep insights into the speaker's emotional state and intent.

---

## **Architecture**

The system follows a **Two-Tier Inference Pipeline** architecture designed for low latency and high accuracy:

- **Tier 1 — Acoustic Emotion Detection (Wav2Vec2)**: 
  - **Latency**: ~1 second.
  - **Purpose**: Real-time tracking of vocal tone and emotion dimensions (Valence, Arousal, Dominance).
  - **Models**: Fine-tuned Wav2Vec2 models optimized for emotional speech feature extraction.

- **Tier 2 — Multimodal Speech Understanding (NVIDIA Canary-Qwen-2.5B)**:
  - **Latency**: ~5 seconds.
  - **Purpose**: High-accuracy transcription (ASR) fused with semantic emotion analysis (what is being said).
  - **Fusion Logic**: Combines acoustic tone and text sentiment using a weighted multimodal scoring system (default: 60% acoustic / 40% text).
  - **Interactive Intelligence**: Enables LLM-powered summarization and Q&A over the full transcript session.

- **Fallback Engine**: 
  - If the high-compute Canary model is unavailable, the system automatically degrades to Tier 1 acoustic-only mode to maintain functionality.

---

## **Workflow Diagram**

```mermaid
graph TD
    A[Microphone Input] --> B[Audio Sliding Window Buffer]
    
    subgraph "Tier 1: Acoustic Analysis (~1s)"
        B --> C[Wav2Vec2 Models]
        C --> D1[Categorical Emotion]
        C --> D2[VAD Dimensionality]
    end
    
    subgraph "Tier 2: Speech Understanding (~5s)"
        B --> E[NVIDIA Canary ASR]
        E --> F[Live Text Transcript]
    end
    
    D1 & D2 & F --> G{Multimodal Fusion}
    G --> H[Final Emotion Prediction]
    
    F --> I[LLM Reasoning - Qwen-2.5B]
    I --> J1[Session Summary]
    I --> J2[Interactive Q&A]
    
    H & F & J1 & J2 --> K[Terminal Dashboard]
```

---

## **File Structure**

```bash
vocal-analyse/
├── canary_audio/          # Scripts for Canary-based ASR and transcription
├── canary_model/          # Local storage for NVIDIA Canary model weights
├── local_emotion_models/  # Local storage for Wav2Vec2 categorical and dimensional models
├── anal.py                # Batch analysis script for audio files
├── download_models.py     # Utility to download and format required emotion models
├── emo.py                 # Main entry point: runs the real-time multimodal dashboard
├── fix_dim.py             # Utility for dimensional weight adjustments
├── fix_weights.py         # Script to fix model weight format issues
├── poq.py                 # (Optional) Helper script for additional processing
└── test_model.py          # Unit testing script for inference verification
```

---

## **Methodology**

1. **Sliding Window Audio Processing**: 
   The system captures audio in real-time and processes it using a **sliding window approach** (typically 3s window with a 1.5s step). This ensures continuous tracking of emotional shifts while maintaining low latency.

2. **Multimodal Emotion Fusion**: 
   Emotions are detected via two distinct paths:
   - **Acoustic Path**: Analyzes the *way* something is said (prosody, pitch, energy).
   - **Text Path**: Analyzes *what* is said (semantic sentiment analysis of the transcript).
   The results are fused into a single unified emotion prediction using a weighted algorithm.

3. **Behavioral Insight Generation**: 
   The system maintains a full session transcript and emotional history. Users can interact with the session data via natural language (e.g., "Summarize the tone of the conversation") using an integrated LLM.

4. **Real-Time Visualization**: 
   A terminal-based dashboard provides live feedback through:
   - Color-coded categorical emotion indicators.
   - VAD (Valence, Arousal, Dominance) dimensional bar charts.
   - Live rolling transcript feed.
   - Session summary and sentiment shift panels.

---

## **Main Techniques**

- **Self-Supervised Learning (SSL)**: Uses pre-trained **Wav2Vec2-Large-XLSR** for robust acoustic feature extraction across various environments and speaker types.
- **Automatic Speech Recognition (ASR)**: Leverages **NVIDIA Canary-1B-Flash** for state-of-the-art transcription with low word error rates (WER).
- **Large Language Model (LLM) Integration**: Incorporates **Qwen-2.5B** for reasoning over transcripts and generating semantic insights.
- **VAD Dimensional Modeling**: Uses the **MSP-Podcast** framework (Valence, Arousal, Dominance) to provide more nuanced emotional tracking than simple categorical labels.
- **Digital Signal Processing (DSP)**: Implements real-time audio normalization, mono-conversion, and resampling to ensure model input consistency.

---

## **Installation & Usage**

### 1. Prerequisites
- Python 3.8+
- CUDA-compatible GPU (12GB+ VRAM recommended for full pipeline)

### 2. Setup
```bash
pip install torch transformers safetensors numpy sounddevice librosa
python download_models.py
```

### 3. Run
```bash
python emo.py
```
