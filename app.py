import os
import sys
import time
import subprocess
from pathlib import Path

# Ensure Windows Taskbar displays custom icon
try:
    import ctypes
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("fortuneanukposi.whispertranscribeai.1.0")
except Exception:
    pass

# Ensure CUDA and cuDNN DLLs are in DLL directory and PATH
py_dir = Path(sys.executable).parent
dll_dirs = [
    py_dir,
    py_dir / "DLLs",
    py_dir / "Lib" / "site-packages" / "ctranslate2",
    py_dir / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
    py_dir / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
    py_dir.parent / "Lib" / "site-packages" / "ctranslate2",
    py_dir.parent / "Lib" / "site-packages" / "nvidia" / "cublas" / "bin",
    py_dir.parent / "Lib" / "site-packages" / "nvidia" / "cudnn" / "bin",
]
for sub in ("cublas", "cudnn", "cuda_nvrtc"):
    try:
        mod = __import__(f"nvidia.{sub}", fromlist=["bin"])
        dll_dirs.append(Path(mod.__file__).parent / "bin")
    except Exception:
        pass
for d in dll_dirs:
    if d.is_dir():
        try:
            os.add_dll_directory(str(d))
        except Exception:
            pass
        d_str = str(d)
        if d_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QIcon
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QListWidget, QListWidgetItem, QTextEdit,
    QProgressBar, QComboBox, QFileDialog, QSplitter, QFrame,
    QMessageBox
)

SUPPORTED_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".wav", ".mp3", ".m4a", ".aac", ".flac"}
COPYRIGHT_TEXT = "© 2026 Fortune Anukposi. All rights reserved."


def detect_gpu_info():
    """Return (has_cuda: bool, gpu_name: str)."""
    try:
        import ctranslate2
        has_cuda = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        has_cuda = False

    if not has_cuda:
        return False, "No CUDA GPU detected"

    gpu_name = "NVIDIA GPU"
    try:
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
            creationflags=creation_flags,
        ).strip()
        if out:
            gpu_name = out.splitlines()[0].strip()
    except Exception:
        pass
    return True, gpu_name


def format_timestamp(seconds: float, srt: bool = False) -> str:
    seconds = max(0.0, float(seconds))
    millis = int((seconds % 1) * 1000)
    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60
    if srt:
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"

class TranscriptionWorker(QThread):
    file_started = pyqtSignal(str, float)
    segment_received = pyqtSignal(str, float, float)
    file_finished = pyqtSignal(str, str, str, str)
    all_finished = pyqtSignal(bool)
    status_updated = pyqtSignal(str)
    error_occurred = pyqtSignal(str)

    def __init__(self, files, model_name="turbo", device="cuda", language=None, custom_output_dir=None):
        super().__init__()
        self.files = [Path(f) for f in files]
        self.model_name = model_name
        self.device = device
        self.language = language
        self.custom_output_dir = Path(custom_output_dir) if custom_output_dir else None
        self.is_cancelled = False

    def _run_transcribe(self, model, file_path):
        segments, info = model.transcribe(
            str(file_path),
            language=self.language,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            beam_size=5
        )
        self.file_started.emit(file_path.name, info.duration)

        all_segments = []
        for seg in segments:
            if self.is_cancelled:
                break
            all_segments.append(seg)
            self.segment_received.emit(seg.text.strip(), seg.start, seg.end)
        return all_segments, info

    def run(self):
        try:
            from faster_whisper import WhisperModel

            active_device = self.device
            self.status_updated.emit(f"Loading Whisper model '{self.model_name}' on {active_device.upper()}...")

            compute_type = "float16" if active_device == "cuda" else "int8"
            try:
                model = WhisperModel(self.model_name, device=active_device, compute_type=compute_type)
            except Exception as e:
                if active_device == "cuda":
                    self.status_updated.emit(f"GPU notice ({e}). Switching to CPU (int8)...")
                    active_device = "cpu"
                    model = WhisperModel(self.model_name, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
                else:
                    raise

            total_files = len(self.files)
            for idx, file_path in enumerate(self.files, start=1):
                if self.is_cancelled:
                    break

                self.status_updated.emit(f"[{idx}/{total_files}] Processing: {file_path.name}...")
                start_time = time.time()

                try:
                    all_segments, info = self._run_transcribe(model, file_path)
                except Exception as e:
                    err_lower = str(e).lower()
                    is_gpu_err = active_device == "cuda" and any(
                        tok in err_lower for tok in ("cublas", "cuda", "cudnn", "out of memory", "cudnn_ops", "nvrtc")
                    )
                    if is_gpu_err and not self.is_cancelled:
                        self.status_updated.emit(f"GPU runtime notice ({e}). Falling back to CPU (int8)...")
                        active_device = "cpu"
                        model = WhisperModel(self.model_name, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4)
                        start_time = time.time()
                        all_segments, info = self._run_transcribe(model, file_path)
                    else:
                        raise

                if self.is_cancelled:
                    break

                out_dir = self.custom_output_dir if self.custom_output_dir else file_path.parent
                out_dir.mkdir(parents=True, exist_ok=True)
                base = file_path.stem

                # 1. Plain text
                txt_path = out_dir / f"{base}.txt"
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

                # 2. Timestamped text
                ts_path = out_dir / f"{base}_timestamped.txt"
                with open(ts_path, "w", encoding="utf-8") as f:
                    for seg in all_segments:
                        f.write(f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}] {seg.text.strip()}\n")

                # 3. Subtitles (.srt)
                srt_path = out_dir / f"{base}.srt"
                with open(srt_path, "w", encoding="utf-8") as f:
                    for i, seg in enumerate(all_segments, start=1):
                        f.write(f"{i}\n{format_timestamp(seg.start, srt=True)} --> {format_timestamp(seg.end, srt=True)}\n{seg.text.strip()}\n\n")

                elapsed = time.time() - start_time
                speedup = info.duration / max(elapsed, 0.1)
                self.status_updated.emit(f"Completed {file_path.name} in {elapsed:.1f}s ({speedup:.1f}x realtime)")
                self.file_finished.emit(file_path.name, str(txt_path), str(ts_path), str(srt_path))

            if not self.is_cancelled:
                self.status_updated.emit("All tasks completed successfully!")
                self.all_finished.emit(True)
            else:
                self.status_updated.emit("Transcription cancelled.")
                self.all_finished.emit(False)

        except Exception as e:
            self.error_occurred.emit(str(e))

    def cancel(self):
        self.is_cancelled = True

class DragDropListWidget(QListWidget):
    file_dropped = pyqtSignal(str)
    folder_dropped = pyqtSignal(Path)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragDropMode(QListWidget.DragDropMode.DropOnly)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                    self.file_dropped.emit(str(p))
                elif p.is_dir():
                    self.folder_dropped.emit(p)
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

class TranscribeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Whisper Transcribe AI — GPU Edition")
        self.resize(1120, 750)
        self.setAcceptDrops(True)
        self.worker = None
        self.current_duration = 0.0
        self.output_directory = None
        self.has_cuda, self.gpu_name = detect_gpu_info()

        # Set Application Icon
        icon_path = Path(__file__).parent / "icon.png"
        if icon_path.is_file():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.init_ui()
        self.apply_dark_theme()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event):
        if event.mimeData().hasUrls():
            added = 0
            for url in event.mimeData().urls():
                p = Path(url.toLocalFile())
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                    self.add_file_to_list(str(p))
                    added += 1
                elif p.is_dir():
                    self.add_folder_files(p)
                    added += 1
            if added == 0:
                self.status_label.setText("No supported media files found in dropped item(s).")
            event.acceptProposedAction()
        else:
            super().dropEvent(event)

    def update_hw_badge(self):
        use_gpu = "GPU" in self.device_combo.currentText()
        if use_gpu and self.has_cuda:
            self.hw_badge.setText(f"🟢 {self.gpu_name} (CUDA FP16 Active)")
            self.hw_badge.setStyleSheet("""
                background-color: #1b4332;
                color: #74c69d;
                padding: 6px 12px;
                border-radius: 12px;
                font-weight: bold;
                font-size: 12px;
                border: 1px solid #2d6a4f;
            """)
        elif use_gpu and not self.has_cuda:
            self.hw_badge.setText("🟡 No CUDA GPU Detected (Will Fallback to CPU)")
            self.hw_badge.setStyleSheet("""
                background-color: #3d3115;
                color: #ffd166;
                padding: 6px 12px;
                border-radius: 12px;
                font-weight: bold;
                font-size: 12px;
                border: 1px solid #66501f;
            """)
        else:
            self.hw_badge.setText("🔵 CPU Mode (Multi-Thread INT8)")
            self.hw_badge.setStyleSheet("""
                background-color: #1a2d42;
                color: #90e0ef;
                padding: 6px 12px;
                border-radius: 12px;
                font-weight: bold;
                font-size: 12px;
                border: 1px solid #2b4c7e;
            """)

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout(main_widget)
        main_layout.setContentsMargins(16, 16, 16, 12)
        main_layout.setSpacing(12)

        # Header Bar
        header_layout = QHBoxLayout()
        title_label = QLabel("🎙️ Whisper Transcribe AI")
        title_label.setStyleSheet("font-size: 20px; font-weight: bold; color: #ffffff;")
        header_layout.addWidget(title_label)

        header_layout.addStretch()

        # Hardware Badge
        self.hw_badge = QLabel("🟢 NVIDIA GTX 1650 (CUDA FP16 Active)")
        self.hw_badge.setStyleSheet("""
            background-color: #1b4332;
            color: #74c69d;
            padding: 6px 12px;
            border-radius: 12px;
            font-weight: bold;
            font-size: 12px;
            border: 1px solid #2d6a4f;
        """)
        header_layout.addWidget(self.hw_badge)

        # About Button
        btn_about = QPushButton("ℹ️ About")
        btn_about.setStyleSheet("""
            background-color: #262633;
            color: #b0c4de;
            padding: 5px 12px;
            border-radius: 6px;
            font-size: 12px;
            border: 1px solid #3d3d52;
        """)
        btn_about.clicked.connect(self.show_about_dialog)
        header_layout.addWidget(btn_about)

        main_layout.addLayout(header_layout)

        # Settings Bar
        settings_frame = QFrame()
        settings_frame.setStyleSheet("background-color: #1a1a22; border-radius: 8px; padding: 6px;")
        settings_layout = QHBoxLayout(settings_frame)
        settings_layout.setContentsMargins(8, 6, 8, 6)

        settings_layout.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["turbo (Fastest + High Accuracy)", "small", "medium", "large-v3"])
        settings_layout.addWidget(self.model_combo)

        settings_layout.addWidget(QLabel("Device:"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["GPU (CUDA)", "CPU (Multi-Thread)"])
        if not self.has_cuda:
            self.device_combo.setCurrentIndex(1)
        self.device_combo.currentTextChanged.connect(lambda _: self.update_hw_badge())
        self.update_hw_badge()
        settings_layout.addWidget(self.device_combo)

        settings_layout.addWidget(QLabel("Language:"))
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["Auto-Detect", "English (en)", "Yoruba (yo)", "Spanish (es)", "French (fr)"])
        settings_layout.addWidget(self.lang_combo)

        settings_layout.addStretch()

        self.btn_dest = QPushButton("📁 Output: Same as Input File")
        self.btn_dest.clicked.connect(self.choose_output_dir)
        settings_layout.addWidget(self.btn_dest)

        main_layout.addWidget(settings_frame)

        # Splitter Layout (Left: Queue, Right: Live Transcript)
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel: Queue & Actions
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(8)

        queue_header = QHBoxLayout()
        queue_label = QLabel("Files to Transcribe:")
        queue_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        queue_header.addWidget(queue_label)

        queue_header.addStretch()
        btn_clear = QPushButton("Clear")
        btn_clear.clicked.connect(self.clear_queue)
        queue_header.addWidget(btn_clear)
        left_layout.addLayout(queue_header)

        # Drag & Drop File List
        self.file_list = DragDropListWidget(self)
        self.file_list.file_dropped.connect(self.add_file_to_list)
        self.file_list.folder_dropped.connect(self.add_folder_files)
        left_layout.addWidget(self.file_list)

        # File buttons
        btn_layout = QHBoxLayout()
        btn_add_files = QPushButton("➕ Add Media Files")
        btn_add_files.clicked.connect(self.browse_files)
        btn_add_folder = QPushButton("📂 Add Folder")
        btn_add_folder.clicked.connect(self.browse_folder)
        btn_layout.addWidget(btn_add_files)
        btn_layout.addWidget(btn_add_folder)
        left_layout.addLayout(btn_layout)

        # Start / Stop Buttons
        action_layout = QHBoxLayout()
        self.btn_start = QPushButton("🚀 Start Transcription")
        self.btn_start.setStyleSheet("""
            background-color: #2b9348;
            color: white;
            font-size: 15px;
            font-weight: bold;
            padding: 10px;
            border-radius: 6px;
        """)
        self.btn_start.clicked.connect(self.start_transcription)
        
        self.btn_stop = QPushButton("⏹️ Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setStyleSheet("""
            background-color: #d90429;
            color: white;
            font-size: 15px;
            font-weight: bold;
            padding: 10px;
            border-radius: 6px;
        """)
        self.btn_stop.clicked.connect(self.stop_transcription)

        action_layout.addWidget(self.btn_start)
        action_layout.addWidget(self.btn_stop)
        left_layout.addLayout(action_layout)

        splitter.addWidget(left_panel)

        # Right Panel: Live Transcript Viewer
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        right_header = QHBoxLayout()
        transcript_label = QLabel("Live Transcription:")
        transcript_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        right_header.addWidget(transcript_label)

        right_header.addStretch()

        btn_copy = QPushButton("📋 Copy All")
        btn_copy.clicked.connect(self.copy_transcript)
        right_header.addWidget(btn_copy)

        btn_open_folder = QPushButton("📂 Open Output Folder")
        btn_open_folder.clicked.connect(self.open_output_folder)
        right_header.addWidget(btn_open_folder)
        right_layout.addLayout(right_header)

        self.transcript_view = QTextEdit()
        self.transcript_view.setReadOnly(True)
        self.transcript_view.setFont(QFont("Consolas", 11))
        right_layout.addWidget(self.transcript_view)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 6)
        main_layout.addWidget(splitter)

        # Progress Bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #3d3d4e;
                border-radius: 5px;
                text-align: center;
                background-color: #1c1c24;
                height: 18px;
            }
            QProgressBar::chunk {
                background-color: #38b000;
                border-radius: 4px;
            }
        """)
        main_layout.addWidget(self.progress_bar)

        # Footer Layout: Status & Copyright
        footer_layout = QHBoxLayout()
        self.status_label = QLabel("Ready. Drag and drop audio or video files to begin.")
        self.status_label.setStyleSheet("color: #90e0ef; font-size: 12px;")
        footer_layout.addWidget(self.status_label)

        footer_layout.addStretch()

        copyright_label = QLabel(COPYRIGHT_TEXT)
        copyright_label.setStyleSheet("color: #6c757d; font-size: 11px; font-weight: 500;")
        footer_layout.addWidget(copyright_label)

        main_layout.addLayout(footer_layout)

    def show_about_dialog(self):
        msg = QMessageBox(self)
        msg.setWindowTitle("About Whisper Transcribe AI")
        msg.setText(
            "<h3>Whisper Transcribe AI — GPU Edition</h3>"
            f"<p><b>{COPYRIGHT_TEXT}</b></p>"
            "<p>A high-performance, private, offline speech-to-text desktop application powered by OpenAI's Whisper "
            "and NVIDIA GPU hardware acceleration.</p>"
            "<hr>"
            "<p><b>Features:</b></p>"
            "<ul>"
            "<li>NVIDIA CUDA FP16 GPU Acceleration</li>"
            "<li>VAD (Voice Activity Detection) Silence Filtering</li>"
            "<li>Supports MP4, MKV, MOV, WAV, MP3, M4A, FLAC</li>"
            "<li>Exports Plain Text, Timestamps, and Subtitles (.SRT)</li>"
            "</ul>"
        )
        icon_path = Path(__file__).parent / "icon.png"
        if icon_path.is_file():
            msg.setIconPixmap(QIcon(str(icon_path)).pixmap(64, 64))
        msg.exec()

    def add_file_to_list(self, file_path):
        normalized = str(Path(file_path).resolve())
        norm_key = os.path.normcase(normalized)
        for i in range(self.file_list.count()):
            existing = self.file_list.item(i).data(Qt.ItemDataRole.UserRole)
            if existing and os.path.normcase(existing) == norm_key:
                return
        item = QListWidgetItem(f"📄 {Path(normalized).name}")
        item.setData(Qt.ItemDataRole.UserRole, normalized)
        self.file_list.addItem(item)

    def add_folder_files(self, folder_path):
        count = 0
        for f in Path(folder_path).rglob("*"):
            if any(part.startswith(".") for part in f.parts):
                continue
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                self.add_file_to_list(str(f))
                count += 1
        if count > 0:
            self.status_label.setText(f"Added {count} files from folder: {folder_path.name}")

    def browse_files(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Video or Audio Files", "",
            "Media Files (*.mp4 *.mkv *.mov *.avi *.wav *.mp3 *.m4a *.aac *.flac);;All Files (*.*)"
        )
        for f in files:
            self.add_file_to_list(f)

    def browse_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder Containing Media")
        if folder:
            self.add_folder_files(Path(folder))

    def clear_queue(self):
        self.file_list.clear()

    def choose_output_dir(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if folder:
            self.output_directory = folder
            self.btn_dest.setText(f"📁 Output: {Path(folder).name}")
        else:
            self.output_directory = None
            self.btn_dest.setText("📁 Output: Same as Input File")

    def start_transcription(self):
        if self.file_list.count() == 0:
            QMessageBox.information(self, "No Files", "Please add at least one audio or video file to transcribe.")
            return

        files = [self.file_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.file_list.count())]
        
        model_text = self.model_combo.currentText().split()[0]
        model_name = "turbo" if model_text == "turbo" else model_text

        device = "cuda" if "GPU" in self.device_combo.currentText() else "cpu"

        lang_text = self.lang_combo.currentText()
        language = None
        if "(" in lang_text:
            language = lang_text.split("(")[-1].replace(")", "").strip()

        self.transcript_view.clear()
        self.progress_bar.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

        self.worker = TranscriptionWorker(
            files=files,
            model_name=model_name,
            device=device,
            language=language,
            custom_output_dir=self.output_directory
        )

        self.worker.status_updated.connect(self.status_label.setText)
        self.worker.file_started.connect(self.on_file_started)
        self.worker.segment_received.connect(self.on_segment_received)
        self.worker.file_finished.connect(self.on_file_finished)
        self.worker.all_finished.connect(self.on_all_finished)
        self.worker.error_occurred.connect(self.on_error)
        self.worker.start()

    def stop_transcription(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.status_label.setText("Stopping worker thread...")
            self.btn_stop.setEnabled(False)

    def on_file_started(self, filename, duration):
        self.current_duration = duration
        self.progress_bar.setValue(0)
        self.transcript_view.append(f"\n--- Starting: {filename} (Duration: {format_timestamp(duration)}) ---\n")

    def on_segment_received(self, text, start, end):
        ts = f"[{format_timestamp(start)} -> {format_timestamp(end)}]"
        self.transcript_view.append(f"{ts} {text}")
        if self.current_duration > 0:
            pct = min(int((end / self.current_duration) * 100), 100)
            self.progress_bar.setValue(pct)

    def on_file_finished(self, filename, txt_path, ts_path, srt_path):
        self.transcript_view.append(f"\n✅ Finished: {filename}")
        self.transcript_view.append(f"  • Standard Text: {txt_path}")
        self.transcript_view.append(f"  • Subtitles (.srt): {srt_path}\n")

    def on_all_finished(self, completed=True):
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if completed:
            self.progress_bar.setValue(100)

    def on_error(self, err_msg):
        self.status_label.setText(f"Error: {err_msg}")
        QMessageBox.critical(self, "Transcription Error", f"An error occurred:\n{err_msg}")
        self.on_all_finished(completed=False)

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(5000)
        event.accept()

    def copy_transcript(self):
        text = self.transcript_view.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.status_label.setText("Copied transcript to clipboard!")

    def open_output_folder(self):
        folder = self.output_directory
        if not folder and self.file_list.count() > 0:
            folder = str(Path(self.file_list.item(0).data(Qt.ItemDataRole.UserRole)).parent)
        if folder and os.path.exists(folder):
            os.startfile(folder)
        else:
            os.startfile(os.getcwd())

    def apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget {
                background-color: #121216;
                color: #e0e0e0;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            QListWidget {
                background-color: #181820;
                border: 1px solid #2d2d3a;
                border-radius: 8px;
                padding: 6px;
                font-size: 13px;
            }
            QListWidget::item {
                padding: 6px 8px;
                border-radius: 4px;
                margin-bottom: 2px;
            }
            QListWidget::item:selected {
                background-color: #2b4c7e;
                color: #ffffff;
            }
            QTextEdit {
                background-color: #181820;
                border: 1px solid #2d2d3a;
                border-radius: 8px;
                padding: 8px;
                color: #f1f1f1;
            }
            QPushButton {
                background-color: #282836;
                border: 1px solid #3d3d52;
                border-radius: 6px;
                padding: 6px 14px;
                color: #ffffff;
                font-weight: 500;
            }
            QPushButton:hover {
                background-color: #353548;
            }
            QPushButton:pressed {
                background-color: #222230;
            }
            QComboBox {
                background-color: #282836;
                border: 1px solid #3d3d52;
                border-radius: 6px;
                padding: 4px 8px;
                color: #ffffff;
            }
            QComboBox QAbstractItemView {
                background-color: #20202c;
                selection-background-color: #2b4c7e;
                color: #ffffff;
            }
        """)

def main():
    app = QApplication(sys.argv)
    window = TranscribeApp()
    window.show()
    window.raise_()
    window.activateWindow()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
