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

current_language = None
transcribe_pipe = None
align_model = None
align_metadata = None

def load_models(language="hinglish"):
    global current_language, transcribe_pipe, align_model, align_metadata
    
    if current_language == language:
        return
    
    print(f"Loading {language} models...")
    current_language = language
    model_config = MODELS.get(language, MODELS["hinglish"])
    
    # --- OPTIMIZATION: Use SDPA for faster attention ---
    print(f"Loading transcription model: {model_config['transcribe_model']}...")
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_config['transcribe_model'],
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        # SDPA is faster on T4 GPUs (PyTorch 2.0+)
        attn_implementation="sdpa" 
    ).to(device)
    
    processor = AutoProcessor.from_pretrained(model_config['transcribe_model'])
    
    transcribe_pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
        device=0 if device.startswith("cuda") else -1,
        # Chunking is required for batching to work
        chunk_length_s=30,
        generate_kwargs={"task": "transcribe", "language": model_config['align_language']}
    )
    
    # Load Alignment Model
    print(f"Loading alignment model for {model_config['align_language']}...")
    try:
        align_model, align_metadata = whisperx.load_align_model(
            language_code=model_config['align_language'], 
            device=device
        )
    except Exception as e:
        print(f"Error loading alignment model: {e}")
        align_model = None
        align_metadata = None

load_models("hinglish")

def transcribe(audio_path, language="hinglish"):
    print(f"=== TRANSCRIBE CALLED: {language} ===")
    load_models(language)
    
    # --- OPTIMIZATION: Enable Batching ---
    # batch_size=16 is the sweet spot for T4 GPU (16GB VRAM)
    print("Transcribing (Batched)...")
    raw_result = transcribe_pipe(
        audio_path, 
        return_timestamps=False,
        batch_size=16 
    )
    
    full_text = raw_result["text"]
    
    # (The rest of your alignment logic remains the same)
    if align_model is None:
        # Fallback logic...
        sentences = full_text.split('. ')
        return {"text": full_text, "chunks": [{"text": s, "timestamp": (i*2, (i+1)*2)} for i, s in enumerate(sentences)]}

    print("Creating segments for alignment...")
    # ... [Keep your existing alignment logic here] ...
    
    # Re-implementing your simple segmentation logic for brevity:
    sentences = []
    for sent in full_text.split('. '):
        if sent.strip():
            sentences.append(sent.strip() + ('.' if not sent.endswith('.') else ''))
    
    if not sentences: sentences = [full_text]

    import torchaudio
    try:
        info = torchaudio.info(audio_path)
        duration = info.num_frames / info.sample_rate
    except:
        duration = len(sentences) * 3.0
    
    seg_dur = duration / max(len(sentences), 1)
    segments = [{"text": t, "start": i*seg_dur, "end": (i+1)*seg_dur} for i, t in enumerate(sentences)]
    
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
        
        final_chunks = []
        for seg in aligned_result.get("segments", []):
            for word_info in seg.get("words", []):
                if "start" in word_info:
                    final_chunks.append({
                        "text": word_info["word"],
                        "timestamp": (word_info["start"], word_info["end"])
                    })
        
        return {"text": full_text, "chunks": final_chunks}
    except Exception as e:
        print(f"Alignment failed: {e}")
        return {"text": full_text, "chunks": []}