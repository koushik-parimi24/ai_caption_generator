import torch
from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq, pipeline
import whisperx
import os

print("checking device")
device = "cuda:0" if torch.cuda.is_available() else "cpu"
print("Using ", device)

# Model configurations
MODELS = {
    "hinglish": {
        "transcribe_model": "Oriserve/Whisper-Hindi2Hinglish-Apex",
        "align_language": "hi"
    },
    "tinglish": {
        "transcribe_model": "openai/whisper-large-v3",
        "align_language": "te"
    }
}

# Global variables for loaded models
current_language = None
transcribe_pipe = None
align_model = None
align_metadata = None

def load_models(language="hinglish"):
    global current_language, transcribe_pipe, align_model, align_metadata
    
    # Skip if already loaded
    if current_language == language:
        print(f"{language} models already loaded")
        return
    
    print(f"Loading {language} models...")
    current_language = language
    
    model_config = MODELS.get(language, MODELS["hinglish"])
    
    # 1. Load Transcription Model
    print(f"Loading transcription model: {model_config['transcribe_model']}...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_config['transcribe_model'],
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True,
        use_safetensors=True
    ).to(device)
    
    processor = AutoProcessor.from_pretrained(model_config['transcribe_model'])
    
    transcribe_pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        device=0 if device.startswith("cuda") else -1,
        chunk_length_s=30,
        generate_kwargs={"task": "transcribe", "language": model_config['align_language']}
    )
    
    # 2. Load Alignment Model
    print(f"Loading alignment model for {model_config['align_language']}...")
    try:
        align_model, align_metadata = whisperx.load_align_model(
            language_code=model_config['align_language'], 
            device=device
        )
        print(f"{language} alignment model loaded successfully!")
    except Exception as e:
        print(f"Error loading alignment model: {e}")
        align_model = None
        align_metadata = None
    
    print(f"{language} models loaded successfully!")

# Load default (Hinglish) models on startup
load_models("hinglish")

def transcribe(audio_path, language="hinglish"):
    # Debug: Log received language parameter
    print(f"=== TRANSCRIBE CALLED ===")
    print(f"Requested language: {language}")
    print(f"Audio path: {audio_path}")
    
    # Load models for selected language
    load_models(language)
    
    # Step 1: Get ONLY the text from transcription model (ignore timestamps)
    print(f"Transcribing with {language} model (text only)...")
    raw_result = transcribe_pipe(audio_path, return_timestamps=False)
    
    full_text = raw_result["text"]
    print(f"Transcribed text: {full_text[:100] if len(full_text) > 100 else full_text}...")
    
    if align_model is None:
        print("Alignment model not available, returning text-only result.")
        # Return with dummy chunks (one chunk per sentence)
        sentences = full_text.split('. ')
        chunks = []
        for i, sent in enumerate(sentences):
            if sent.strip():
                chunks.append({
                    "text": sent.strip(),
                    "timestamp": (i * 2.0, (i + 1) * 2.0)  # Dummy timestamps
                })
        return {
            "text": full_text,
            "chunks": chunks
        }

    # Step 2: Create rough segments from the full text
    print("Creating segments for alignment...")
    sentences = []
    for sent in full_text.split('. '):
        sent = sent.strip()
        if sent:
            sentences.append(sent + ('.' if not sent.endswith('.') else ''))
    
    if not sentences:
        sentences = [full_text]
    
    # Create segments with rough timestamps (evenly distributed)
    import torchaudio
    try:
        audio_info = torchaudio.info(audio_path)
        total_duration = audio_info.num_frames / audio_info.sample_rate
    except:
        # Fallback: estimate duration
        total_duration = len(sentences) * 3.0
    
    segment_duration = total_duration / max(len(sentences), 1)
    segments = []
    for i, text in enumerate(sentences):
        segments.append({
            "text": text,
            "start": i * segment_duration,
            "end": (i + 1) * segment_duration
        })
    
    # Step 3: Align with WhisperX
    print("Aligning with WhisperX...")
    try:
        aligned_result = whisperx.align(
            segments, 
            align_model, 
            align_metadata, 
            audio_path, 
            device, 
            return_char_alignments=False
        )
        
        # Step 4: Extract word-level timestamps
        final_chunks = []
        for seg in aligned_result.get("segments", []):
            for word_info in seg.get("words", []):
                final_chunks.append({
                    "text": word_info["word"],
                    "timestamp": (word_info["start"], word_info["end"])
                })
            
        print(f"Alignment complete! Generated {len(final_chunks)} word-level chunks")
        return {
            "text": full_text,
            "chunks": final_chunks
        }
    except Exception as e:
        print(f"Alignment failed: {e}")
        import traceback
        traceback.print_exc()
        # Return dummy chunks on failure
        return {
            "text": full_text,
            "chunks": [{"text": s, "timestamp": (i * 2.0, (i + 1) * 2.0)} for i, s in enumerate(sentences)]
        }