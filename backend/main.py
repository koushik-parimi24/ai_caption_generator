# backend/main.py
import os
import uuid
import subprocess

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from models.whispher_model import transcribe

app = FastAPI()

# CORS (dev: allow everything; later restrict)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# make sure folders exist
os.makedirs("uploads", exist_ok=True)
os.makedirs("audio", exist_ok=True)
os.makedirs("captions", exist_ok=True)

# serve video & caption files
app.mount("/videos", StaticFiles(directory="uploads"), name="videos")
app.mount("/captions", StaticFiles(directory="captions"), name="captions")


@app.get("/")
def root():
    return {"status": "ok", "message": "Caption backend running"}


# ---------- helpers ----------

def extract_audio(video_path: str, audio_path: str):
    """
    Use ffmpeg to extract mono 16kHz WAV audio from the video.
    Requires ffmpeg/ffprobe in PATH.
    """
    # -y: overwrite, -vn: drop video, -ac: mono, -ar: 16kHz
cmd = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        # Use the 'fast' or 'veryfast' preset to speed up CPU encoding
        "-preset", "fast", 
        "-vf", f"subtitles='{srt_path_escaped}':force_style='FontName=Arial,FontSize=16,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,Alignment=2,MarginV=50'",
        "-c:a", "copy",
        output_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")


def get_audio_duration(audio_path: str) -> float:
    """
    Get audio duration in seconds using ffprobe.
    We'll use this to set the SRT end time.
    """
    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1",
        audio_path,
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")
    return float(result.stdout.strip())


def seconds_to_srt_time(seconds: float) -> str:
    """
    Convert seconds -> SRT timestamp (HH:MM:SS,mmm)
    """
    ms = int(seconds * 1000)
    hours = ms // 3_600_000
    ms %= 3_600_000
    minutes = ms // 60_000
    ms %= 60_000
    seconds_ = ms // 1000
    ms %= 1000
    return f"{hours:02}:{minutes:02}:{seconds_:02},{ms:03}"


def save_srt(chunks: list, srt_path: str, min_duration: float = 0.0, offset: float = 0.0):
    """
    Create SRT file from Whisper chunks (words).
    Generates one subtitle per word (karaoke style).
    Applies min_duration (seconds) and offset (seconds).
    """
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, chunk in enumerate(chunks, start=1):
            text = chunk["text"].strip()
            # timestamp is (start, end) from whisperx
            ts = chunk.get("timestamp")
            
            if ts is None:
                continue
                
            start, end = ts
            
            # Handle edge case where end might be None
            if end is None:
                end = start + 0.5
            
            # Apply offset
            start += offset
            end += offset
            
            # Apply min duration
            duration = end - start
            if duration < min_duration:
                end = start + min_duration
            
            start_str = seconds_to_srt_time(start)
            end_str = seconds_to_srt_time(end)
            
            f.write(f"{i}\n{start_str} --> {end_str}\n{text}\n\n")


def burn_captions(video_path: str, srt_path: str, output_path: str):
    """
    Burn subtitles into the video using ffmpeg.
    """
    # Note: ffmpeg requires escaping for the subtitles filter path
    # On Windows, we need to handle path separators carefully
    srt_path_escaped = srt_path.replace("\\", "/").replace(":", "\\:")
    
    # Alignment=2 (Bottom Center), MarginV=50 (pixels from bottom)
    cmd = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vf", f"subtitles='{srt_path_escaped}':force_style='FontName=Arial,FontSize=16,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BorderStyle=1,Outline=1,Shadow=0,Alignment=2,MarginV=50'",
        "-c:a", "copy",
        output_path
    ]
    
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg burn failed: {result.stderr}")


# ---------- main endpoint ----------

@app.post("/generate-captions")
async def generate_captions(
    file: UploadFile = File(...),
    min_duration: float = Form(0.0),
    offset: float = Form(0.0),
    language: str = Form("hinglish")
):
    """
    1. Save uploaded video
    2. Extract audio with ffmpeg
    3. Run Whisper transcription (language-specific)
    4. Generate basic SRT file
    5. Return URLs for video + captions + raw text
    """

    # basic validation
    if not file.content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Please upload a video file")

    # unique id for this job
    file_id = str(uuid.uuid4())

    # paths
    video_ext = os.path.splitext(file.filename)[1] or ".mp4"
    video_path = os.path.join("uploads", f"{file_id}{video_ext}")
    audio_path = os.path.join("audio", f"{file_id}.wav")
    srt_path = os.path.join("captions", f"{file_id}.srt")
    burned_video_path = os.path.join("uploads", f"{file_id}_burned{video_ext}")

    # 1. save video
    with open(video_path, "wb") as out:
        out.write(await file.read())

    try:
        # 2. extract audio
        extract_audio(video_path, audio_path)

        # 3. transcribe audio with selected language
        result = transcribe(audio_path, language=language)
        text = result["text"]
        chunks = result.get("chunks", [])

        # 4. get duration (still useful for debug or other things)
        # duration = get_audio_duration(audio_path)

        # 5. save SRT
        save_srt(chunks, srt_path, min_duration=min_duration, offset=offset)

        # 6. burn captions
        # We need absolute path for ffmpeg subtitles filter usually, or relative works if simple
        # Let's use absolute path to be safe for the filter string
        abs_srt_path = os.path.abspath(srt_path)
        burn_captions(video_path, abs_srt_path, burned_video_path)

    except Exception as e:
        import traceback
        traceback.print_exc()
        # for now just return error msg
        raise HTTPException(status_code=500, detail=str(e))

    # 6. response with URLs (your frontend will use these)
    return {
        "id": file_id,
        "videoUrl": f"/videos/{file_id}{video_ext}",
        "burnedVideoUrl": f"/videos/{file_id}_burned{video_ext}",
        "captionUrl": f"/captions/{file_id}.srt",
        "text": text,
    }
