import os
import sys
import argparse
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

# Configure NVIDIA CUDA / cuBLAS / cuDNN DLL paths if installed via pip
for sub in ["cublas", "cudnn", "cuda_nvrtc"]:
    try:
        pkg = f"nvidia.{sub}"
        mod = __import__(pkg, fromlist=["bin"])
        bin_dir = os.path.join(os.path.dirname(mod.__file__), "bin")
        if os.path.isdir(bin_dir):
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(bin_dir)
            os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    except Exception:
        pass

def format_timestamp(seconds: float, srt: bool = False) -> str:
    """Format seconds into HH:MM:SS or HH:MM:SS,mmm for SRT."""
    seconds = max(0.0, float(seconds))
    millis = int((seconds % 1) * 1000)
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if srt:
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

def get_device_and_compute_type(requested_device: str = "auto"):
    """Determine the best device (cuda or cpu) and compute_type."""
    if requested_device == "cpu":
        return "cpu", "int8"
    
    # Try importing ctranslate2 and checking cuda support
    try:
        import ctranslate2
        cuda_supported = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        cuda_supported = False
        
    if requested_device == "cuda" or (requested_device == "auto" and cuda_supported):
        return "cuda", "float16"
    return "cpu", "int8"

def load_model_with_fallback(model_name: str, device: str, compute_type: str):
    """Load faster-whisper model with fallback to CPU if CUDA lacks libraries."""
    from faster_whisper import WhisperModel

    if device == "cuda":
        try:
            print(f"Loading '{model_name}' on GPU (CUDA, {compute_type})...")
            return WhisperModel(model_name, device="cuda", compute_type=compute_type)
        except Exception as e:
            print(f"\n[Notice] Could not initialize GPU with CUDA: {e}")
            print("Falling back to multi-threaded CPU execution (int8)...\n")
            
    print(f"Loading '{model_name}' on CPU (int8)...")
    return WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)

def transcribe_file(file_path: Path, model, language: str = None, model_name: str = "turbo"):
    print(f"\n========================================================")
    print(f"Transcribing: {file_path.name}")
    print(f"File size: {file_path.stat().st_size / (1024 * 1024):.2f} MB")
    print(f"========================================================")
    
    start_time = time.time()
    
    try:
        segments, info = model.transcribe(
            str(file_path),
            language=language,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            beam_size=5
        )
        
        print(f"Detected language: '{info.language}' with probability {info.language_probability:.2%}")
        print(f"Audio duration: {format_timestamp(info.duration)}")
        print("Processing audio segments...\n")
        
        all_segments = []
        for seg in segments:
            all_segments.append(seg)
            ts = f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}]"
            print(f"{ts} {seg.text.strip()}")
            
    except Exception as e:
        err_msg = str(e).lower()
        if "cublas" in err_msg or "cuda" in err_msg or "cudnn" in err_msg or "out of memory" in err_msg:
            print(f"\n[Notice] GPU acceleration encountered an issue ({e}).")
            print("Seamlessly falling back to 16-thread CPU INT8 engine...\n")
            from faster_whisper import WhisperModel
            fallback_model_name = model_name
            cpu_model = WhisperModel(fallback_model_name, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
            
            segments, info = cpu_model.transcribe(
                str(file_path),
                language=language,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=500),
                beam_size=5
            )
            print(f"Detected language: '{info.language}' with probability {info.language_probability:.2%}")
            print(f"Audio duration: {format_timestamp(info.duration)}")
            print("Processing audio segments...\n")
            
            all_segments = []
            for seg in segments:
                all_segments.append(seg)
                ts = f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}]"
                print(f"{ts} {seg.text.strip()}")
        else:
            raise e
        
    elapsed = time.time() - start_time
    print(f"\nFinished in {elapsed:.1f}s (Speedup: {info.duration / max(elapsed, 0.1):.1f}x realtime)")
    
    # Write outputs
    output_dir = file_path.parent
    base_name = file_path.stem
    
    # 1. Standard plain text
    txt_path = output_dir / f"{base_name}.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        paragraph = []
        for seg in all_segments:
            text = seg.text.strip()
            if text:
                paragraph.append(text)
                if text.endswith((".", "!", "?")) and len(paragraph) >= 3:
                    f.write(" ".join(paragraph) + "\n\n")
                    paragraph = []
        if paragraph:
            f.write(" ".join(paragraph) + "\n")
    print(f" Saved plain text: {txt_path.name}")
    
    # 2. Timestamped transcript
    ts_path = output_dir / f"{base_name}_timestamped.txt"
    with open(ts_path, "w", encoding="utf-8") as f:
        for seg in all_segments:
            f.write(f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}] {seg.text.strip()}\n")
    print(f" Saved timestamps: {ts_path.name}")
    
    # 3. SubRip Subtitles (.srt)
    srt_path = output_dir / f"{base_name}.srt"
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(all_segments, start=1):
            start_ts = format_timestamp(seg.start, srt=True)
            end_ts = format_timestamp(seg.end, srt=True)
            f.write(f"{i}\n{start_ts} --> {end_ts}\n{seg.text.strip()}\n\n")
    print(f" Saved subtitles:  {srt_path.name}")
    print("========================================================\n")

def main():
    parser = argparse.ArgumentParser(description="Offline high-accuracy video and audio transcription tool.")
    parser.add_argument("input", nargs="?", default=".", help="Video/audio file path, or folder containing files.")
    parser.add_argument("--model", default="turbo", help="Whisper model size (e.g., 'turbo', 'small', 'medium', 'large-v3'). Default: turbo")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto", help="Execution device (default: auto)")
    parser.add_argument("--language", default=None, help="Language code (e.g., 'en'). None = auto-detect.")
    
    args = parser.parse_args()
    model_name = args.model
    supported_exts = {".mp4", ".mkv", ".mov", ".avi", ".wav", ".mp3", ".m4a", ".flac", ".aac"}
    
    input_target = Path(args.input).resolve()
    files_to_process = []
    
    if input_target.is_file():
        if input_target.suffix.lower() in supported_exts:
            files_to_process.append(input_target)
        else:
            print(f"Error: File '{input_target.name}' does not have a supported video/audio extension.")
            sys.exit(1)
    elif input_target.is_dir():
        for f in input_target.rglob("*"):
            if any(part.startswith(".") for part in f.parts):
                continue
            if f.is_file() and f.suffix.lower() in supported_exts:
                files_to_process.append(f)
        if not files_to_process:
            print(f"No supported video or audio files found in: {input_target}")
            sys.exit(0)
    else:
        print(f"Error: Path '{input_target}' does not exist.")
        sys.exit(1)
        
    device, compute_type = get_device_and_compute_type(args.device)
    model = load_model_with_fallback(model_name, device, compute_type)
    
    for f in files_to_process:
        try:
            transcribe_file(f, model, language=args.language, model_name=model_name)
        except Exception as e:
            print(f"Error processing {f.name}: {e}")

if __name__ == "__main__":
    main()
