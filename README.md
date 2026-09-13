# 🎙️ Whisper Transcribe AI — GPU Edition

<p align="center">
  <img src="icon.png" width="160" height="160" alt="Whisper Transcribe AI Icon" />
</p>

<p align="center">
  <b>A private, offline, high-accuracy desktop application for video and audio transcription with NVIDIA GPU hardware acceleration.</b>
</p>

<p align="center">
  <b>Copyright © 2026 Fortune Anukposi. All rights reserved.</b>
</p>

---

## ✨ Features

- ⚡ **Native GPU Acceleration**: Uses OpenAI's Whisper (`large-v3-turbo`) accelerated via NVIDIA CUDA FP16 with cuBLAS & cuDNN for ultra-fast transcription.
- 🔒 **100% Free & Private**: Runs entirely offline on your local computer. No cloud APIs, no subscriptions, and no data leaves your machine.
- 🎨 **Modern Desktop GUI**: Sleek dark-themed PyQt6 interface designed for ease of use.
- 📂 **Drag & Drop**: Drop audio or video files directly into the application window.
- 📦 **Batch Processing**: Queue multiple files or entire folders to transcribe in sequence.
- 📜 **Multi-Format Export**:
  - **Standard Text (`.txt`)**: Clean reading paragraphs with punctuation.
  - **Subtitles (`.srt`)**: SubRip subtitle format ready for Premiere Pro, DaVinci Resolve, CapCut, and YouTube.
  - **Timestamped Logs (`_timestamped.txt`)**: Segment-by-segment timestamps `[HH:MM:SS -> HH:MM:SS]`.
- 🔇 **VAD Silence Filtering**: Voice Activity Detection automatically filters out long background silences.
- 🖥️ **Smart Hardware Fallback**: Automatically routes to an optimized multi-threaded CPU engine if an NVIDIA GPU is not available.

---

## 🚀 Quick Start & Installation

### Option A: Automated Setup Wizard (Recommended for any PC)
1. Clone or download this repository onto the computer.
2. Double-click **`setup_wizard.bat`**.
3. The wizard will:
   - Check and configure the Python environment.
   - Automatically detect whether an **NVIDIA GPU** or CPU is present.
   - Install all required libraries and deploy CUDA/cuBLAS runtime DLLs.
   - Create a desktop shortcut with the custom application icon.
4. Launch **Whisper Transcribe AI** from your desktop!

### Option B: Manual Installation
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Optional for NVIDIA GPUs) Install CUDA runtime DLLs
pip install --no-deps nvidia-cublas-cu12 nvidia-cudnn-cu12

# 3. Launch the desktop app
python app.py
```

---

## 🎬 Supported Media Formats

- **Video**: `.mp4`, `.mov`, `.mkv`, `.avi`
- **Audio**: `.wav`, `.mp3`, `.m4a`, `.aac`, `.flac`

---

## 🛠️ Tech Stack

- **GUI**: [PyQt6](https://www.riverbankcomputing.com/software/pyqt/)
- **Inference Engine**: [faster-whisper](https://github.com/SYSTRAN/faster-whisper) (CTranslate2)
- **Model**: OpenAI Whisper `large-v3-turbo`
- **Hardware Backend**: NVIDIA CUDA 12 & cuDNN 9 FP16 / Multi-threaded CPU INT8

---

## 📄 License & Copyright

**Copyright © 2026 Fortune Anukposi. All rights reserved.**

Licensed under the [MIT License](LICENSE).
