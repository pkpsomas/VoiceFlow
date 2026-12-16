"""Unified ASR Engine - VoiceFlow 3.2

Speech recognition engine built on faster-whisper (CTranslate2 backend).

Model Tiers:
- Quick: adaptive low-latency tier (small.en on CPU, distil-large-v3 on CUDA)
- Balanced: distil-large-v3.5 (best speed/quality ratio)
- Quality: large-v3 (highest accuracy)
- Tiny: tiny.en (fastest, lower accuracy — good for testing)
"""

import logging
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _find_dll_in_path(dll_name: str) -> bool:
    path_var = os.environ.get("PATH", "")
    for entry in path_var.split(os.pathsep):
        if not entry:
            continue
        candidate = Path(entry) / dll_name
        if candidate.exists():
            return True
    return False


def _add_dll_search_path(path: Path) -> None:
    lib_path = str(path)
    path_entries = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    if lib_path not in path_entries:
        os.environ["PATH"] = lib_path + os.pathsep + os.environ.get("PATH", "")

    add_dll_directory = getattr(os, "add_dll_directory", None)
    if add_dll_directory is not None:
        try:
            add_dll_directory(lib_path)
        except Exception:
            # PATH fallback above is usually sufficient.
            pass


def _probe_external_torch_lib_dirs() -> list[Path]:
    """Find torch/lib candidates without importing torch (safe for packaged builds)."""
    candidates: list[Path] = []

    env_dir = os.environ.get("VOICEFLOW_TORCH_LIB_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    if getattr(sys, "frozen", False):
        # PyInstaller one-dir layout.
        try:
            exe_dir = Path(sys.executable).resolve().parent
            candidates.extend(
                [
                    exe_dir / "_internal" / "torch" / "lib",
                    exe_dir / "torch" / "lib",
                    exe_dir / "_internal",
                    exe_dir,
                ]
            )
        except Exception:
            pass

        # PyInstaller one-file layout extracts binaries into sys._MEIPASS at runtime.
        # Include this explicitly so CUDA DLL probing works for released one-file EXEs.
        try:
            meipass = getattr(sys, "_MEIPASS", None)
            if meipass:
                meipass_dir = Path(str(meipass))
                candidates.extend(
                    [
                        meipass_dir / "torch" / "lib",
                        meipass_dir / "_internal" / "torch" / "lib",
                        meipass_dir,
                    ]
                )
        except Exception:
            pass

    # Active interpreter environment (source mode).
    candidates.append(Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib")

    probe_roots: list[Path] = []
    try:
        exe_dir = Path(sys.executable).resolve().parent
        probe_roots.extend([exe_dir, exe_dir.parent, exe_dir.parent.parent])
    except Exception:
        pass

    try:
        repo_root = Path(__file__).resolve().parents[3]
        probe_roots.append(repo_root)
    except Exception:
        pass

    probe_roots.append(Path.cwd())

    for root in probe_roots:
        for venv_name in (".venv-gpu", "venv", ".venv"):
            candidates.append(root / venv_name / "Lib" / "site-packages" / "torch" / "lib")

    deduped: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(candidate)
    return deduped


def _register_external_cuda_runtime_path(required_dlls: list[str]) -> bool:
    """Register CUDA runtime DLL directory without importing torch.
    Returns True if a suitable directory was found and registered.
    """
    for candidate in _probe_external_torch_lib_dirs():
        try:
            if not candidate.exists():
                continue
            if not all((candidate / dll).exists() for dll in required_dlls):
                continue
            _add_dll_search_path(candidate)
            return True
        except Exception:
            continue
    return False


def _register_torch_cuda_path(required_dlls: list[str]) -> None:
    """Expose torch CUDA DLLs to PATH/on-dll search when using venv installs on Windows."""
    try:
        import torch
    except Exception:
        return

    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if not torch_lib.exists():
        return

    if not all((torch_lib / dll).exists() for dll in required_dlls):
        return

    _add_dll_search_path(torch_lib)


def _missing_cuda_dlls(required_dlls: list[str]) -> list[str]:
    return [dll for dll in required_dlls if not _find_dll_in_path(dll)]


def _cuda_runtime_ready() -> bool:
    """Best-effort CUDA runtime check for faster-whisper/ctranslate2 on Windows."""
    required_dlls = ["cudnn_ops64_9.dll", "cublas64_12.dll"]
    _register_external_cuda_runtime_path(required_dlls)

    # Source/venv fallback path: keep torch probing for environments that depend on
    # torch-provided CUDA runtime DLL discovery.
    try:
        import torch
        if torch.cuda.is_available():
            _register_torch_cuda_path(required_dlls)
    except Exception:
        # torch is optional for packaged runtime checks.
        pass

    missing = _missing_cuda_dlls(required_dlls)
    if missing:
        logging.getLogger("voiceflow").info(
            "cuda_runtime_unavailable missing_dlls=%s",
            ",".join(missing),
        )
        return False

    # Prefer ctranslate2 capability checks because packaged builds may intentionally
    # exclude torch to avoid DLL init crashes.
    try:
        import ctranslate2

        get_cuda_device_count = getattr(ctranslate2, "get_cuda_device_count", None)
        if callable(get_cuda_device_count):
            try:
                if int(get_cuda_device_count()) <= 0:
                    return False
            except Exception:
                return False

        get_supported_compute_types = getattr(ctranslate2, "get_supported_compute_types", None)
        if callable(get_supported_compute_types):
            try:
                supported = get_supported_compute_types("cuda")
                if not supported:
                    return False
                return True
            except Exception:
                return False
    except Exception:
        # Fall back to torch probing when ctranslate2 probing is unavailable.
        pass

    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


class ModelTier(Enum):
    """Model tiers for easy selection"""
    TINY = "tiny"           # Fastest, lowest accuracy
    QUICK = "quick"         # Fast with good accuracy (adaptive by hardware)
    BALANCED = "balanced"   # Best ratio (distil-large-v3.5)
    QUALITY = "quality"     # Highest accuracy (large-v3)
    VOXTRAL = "voxtral"     # Mistral's new model


@dataclass
class ModelConfig:
    """Configuration for a specific model"""
    name: str
    model_id: str
    backend: str  # "faster-whisper", "whisperx", "voxtral"
    compute_type: str = "int8"
    device: str = "cpu"
    description: str = ""
    size_mb: int = 0
    languages: List[str] = field(default_factory=lambda: ["en"])
    # Languages the user wants decoded (decode preference, not model capability).
    task_languages: List[str] = field(default_factory=lambda: ["en"])
    non_english_beam_size: int = 5
    mixed_language_prompts: Dict[str, str] = field(default_factory=dict)
    api_key: str = ""  # cloud backends only
    supports_diarization: bool = False
    supports_word_timestamps: bool = True
    vad_filter: bool = True
    cpu_threads: int = 0
    asr_num_workers: int = 1
    beam_size: int = 1
    best_of: int = 1
    temperature: float = 0.0
    condition_on_previous_text: bool = False


# Predefined model configurations
MODEL_CONFIGS: Dict[str, ModelConfig] = {
    # Tiny models - for testing and low-resource systems
    "tiny.en": ModelConfig(
        name="Tiny English",
        model_id="tiny.en",
        backend="faster-whisper",
        description="Fastest model, good for testing",
        size_mb=75,
        languages=["en"],
    ),
    "tiny": ModelConfig(
        name="Tiny Multilingual",
        model_id="tiny",
        backend="faster-whisper",
        description="Fastest multilingual model",
        size_mb=75,
    ),

    # Distil-Whisper models - best speed/accuracy ratio (2025)
    "distil-large-v3": ModelConfig(
        name="Distil Large v3",
        model_id="Systran/faster-distil-whisper-large-v3",
        backend="faster-whisper",
        description="6x faster than large-v3, within 1% WER",
        size_mb=1500,
        languages=["en"],
    ),
    "distil-large-v3.5": ModelConfig(
        name="Distil Large v3.5",
        model_id="Systran/faster-distil-whisper-large-v3",
        backend="faster-whisper",
        description="Balanced distil profile on faster-whisper",
        size_mb=1500,
        languages=["en"],
    ),

    # Standard Whisper models
    "small.en": ModelConfig(
        name="Small English",
        model_id="small.en",
        backend="faster-whisper",
        description="Good balance for English only",
        size_mb=500,
        languages=["en"],
    ),
    "small": ModelConfig(
        name="Small Multilingual",
        model_id="small",
        backend="faster-whisper",
        description="Good balance, all Whisper languages",
        size_mb=500,
        languages=["multilingual"],
    ),
    "large-v3-turbo": ModelConfig(
        name="Large v3 Turbo",
        model_id="large-v3-turbo",
        backend="faster-whisper",
        description="Multilingual, near large-v3 accuracy at distil-like speed",
        size_mb=1600,
        languages=["multilingual"],
    ),
    "medium.en": ModelConfig(
        name="Medium English",
        model_id="medium.en",
        backend="faster-whisper",
        description="High accuracy English model",
        size_mb=1500,
        languages=["en"],
    ),
    "large-v3": ModelConfig(
        name="Large v3",
        model_id="large-v3",
        backend="faster-whisper",
        description="Highest accuracy, slower",
        size_mb=3000,
        supports_diarization=True,
    ),

    # WhisperX models (with advanced features)
    "whisperx-large-v3": ModelConfig(
        name="WhisperX Large v3",
        model_id="large-v3",
        backend="whisperx",
        description="Large-v3 with word timestamps and diarization",
        size_mb=3000,
        supports_diarization=True,
        supports_word_timestamps=True,
    ),

    # Cloud backends
    "soniox": ModelConfig(
        name="Soniox (cloud)",
        model_id="stt-async-v6",
        backend="soniox",
        description="Soniox async STT API v6: native multilingual and code-switching",
        size_mb=0,
        languages=["multilingual"],
    ),

    # Voxtral models (Mistral AI - July 2025)
    "voxtral-3b": ModelConfig(
        name="Voxtral 3B",
        model_id="mistralai/Voxtral-Mini-3B-2507",
        backend="voxtral",
        description="Mistral's edge model - beats Whisper large-v3",
        size_mb=2000,
        languages=["en", "es", "fr", "de", "pt", "hi", "nl", "it"],
    ),
}

# Tier to model mapping
TIER_MODELS: Dict[ModelTier, str] = {
    ModelTier.TINY: "tiny.en",
    # QUICK is resolved dynamically per hardware in resolve_tier_model_key().
    ModelTier.QUICK: "distil-large-v3",
    ModelTier.BALANCED: "distil-large-v3.5",
    ModelTier.QUALITY: "large-v3",
    ModelTier.VOXTRAL: "voxtral-3b",
}

# Compatibility aliases for model IDs configured before runtime backend constraints changed.
# faster-whisper requires a CTranslate2 model directory containing model.bin.
FASTER_WHISPER_MODEL_ALIASES: Dict[str, str] = {
    "distil-whisper/distil-large-v3.5": "Systran/faster-distil-whisper-large-v3",
}


# User-facing language spellings → Whisper ISO codes.
LANGUAGE_ALIASES: Dict[str, str] = {
    "gr": "el",
    "greek": "el",
    "ελληνικά": "el",
    "english": "en",
}


def normalize_language_codes(languages) -> List[str]:
    """Normalize a language list to unique Whisper ISO codes (default ['en'])."""
    normalized: List[str] = []
    for lang in languages or []:
        code = str(lang).strip().lower()
        code = LANGUAGE_ALIASES.get(code, code)
        if code and code not in normalized:
            normalized.append(code)
    return normalized or ["en"]


def languages_need_multilingual(languages: List[str]) -> bool:
    return any(lang != "en" for lang in languages)


# English-only model keys → closest multilingual equivalent.
MULTILINGUAL_MODEL_FALLBACKS: Dict[str, str] = {
    "tiny.en": "tiny",
    "small.en": "small",
    "medium.en": "large-v3-turbo",
    "distil-large-v3": "large-v3-turbo",
    "distil-large-v3.5": "large-v3-turbo",
}


def resolve_tier_model_key(tier: ModelTier, device: str = "cpu", multilingual: bool = False) -> str:
    """Resolve model key for a tier using hardware- and language-aware routing.

    QUICK tier is intentionally adaptive:
    - CPU: `small.en` for lower end-to-end dictation latency
    - CUDA: `distil-large-v3` for stronger accuracy with good speed
    When non-English languages are configured, English-only models are swapped
    for their multilingual equivalents.
    """
    if tier == ModelTier.QUICK:
        device_norm = str(device or "cpu").strip().lower()
        if device_norm == "auto":
            device_norm = "cuda" if _cuda_runtime_ready() else "cpu"
        if device_norm != "cuda":
            key = "small.en"
        else:
            key = "distil-large-v3"
    else:
        key = TIER_MODELS.get(tier, "tiny.en")
    if multilingual:
        key = MULTILINGUAL_MODEL_FALLBACKS.get(key, key)
    return key


@dataclass
class TranscriptionSegment:
    """Rich transcription segment with metadata"""
    text: str
    start: float
    end: float
    speaker: Optional[str] = None
    confidence: float = 1.0
    words: Optional[List[Dict[str, Any]]] = None


@dataclass
class TranscriptionResult:
    """Result from transcription"""
    text: str
    segments: List[TranscriptionSegment] = field(default_factory=list)
    language: str = "en"
    duration: float = 0.0
    processing_time: float = 0.0
    confidence: float = 1.0
    words: Optional[List[Dict[str, Any]]] = None
    speaker_count: int = 0


class ASRBackend(ABC):
    """Abstract base class for ASR backends"""

    @abstractmethod
    def load(self) -> None:
        """Load the model"""
        pass

    @abstractmethod
    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> TranscriptionResult:
        """Transcribe audio"""
        pass

    @abstractmethod
    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        pass

    @abstractmethod
    def cleanup(self) -> None:
        """Clean up resources"""
        pass


class FasterWhisperBackend(ASRBackend):
    """Backend using faster-whisper (Distil-Whisper, standard Whisper)"""

    def __init__(self, config: ModelConfig, sample_rate: int = 16000):
        self.config = config
        self.sample_rate = sample_rate
        self._model = None
        self._lock = threading.RLock()
        self._retried_cpu_fallback = False

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return

            model_ref = self._resolve_model_ref(self.config.model_id)
            logger.info(f"Loading faster-whisper model: {model_ref}")
            start_time = time.time()

            try:
                from faster_whisper import WhisperModel

                self._model = self._create_model(WhisperModel, model_ref)

                # Warmup with minimal audio
                warmup_audio = np.zeros(1600, dtype=np.float32)
                list(self._model.transcribe(warmup_audio, language="en"))

                load_time = time.time() - start_time
                logger.info(f"Model loaded in {load_time:.2f}s")

            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                self._model = None
                raise

    def _create_model(self, model_cls, model_ref: str):
        """Create model and gracefully fallback to CPU when CUDA init fails."""
        cpu_threads = int(self.config.cpu_threads or 0)
        if cpu_threads <= 0:
            # Keep one core free for UI/hotkeys; cap to avoid diminishing returns.
            cpu_threads = max(4, min(12, max(1, (os.cpu_count() or 4) - 1)))
        num_workers = max(1, int(self.config.asr_num_workers or 1))

        try:
            return model_cls(
                model_ref,
                device=self.config.device,
                compute_type=self.config.compute_type,
                cpu_threads=cpu_threads,
                num_workers=num_workers,
            )
        except Exception as primary_exc:
            if str(self.config.device).lower() != "cuda":
                raise
            logger.warning(
                "CUDA model init failed (%s). Falling back to CPU int8.",
                primary_exc,
            )
            logging.getLogger("voiceflow").warning(
                "asr_cuda_init_failed error=%s fallback=cpu_int8 model=%s",
                primary_exc,
                model_ref,
            )
            self.config.device = "cpu"
            self.config.compute_type = "int8"
            return model_cls(
                model_ref,
                device="cpu",
                compute_type="int8",
                cpu_threads=cpu_threads,
                num_workers=num_workers,
            )

    @staticmethod
    def _resolve_model_ref(model_id: str) -> str:
        """Prefer pre-fetched local model directory when available."""
        resolved_id = FASTER_WHISPER_MODEL_ALIASES.get(model_id, model_id)
        candidate_ids = [resolved_id]
        if resolved_id != model_id:
            candidate_ids.append(model_id)

        for candidate_id in candidate_ids:
            local_prefetch = Path.home() / ".voiceflow" / "models" / candidate_id.replace("/", "__")
            if local_prefetch.exists():
                return str(local_prefetch)
        return resolved_id

    def _select_language(self, audio: np.ndarray) -> Optional[str]:
        """Pick the decode language from the configured task languages.

        Single language: pinned directly. Multiple: detect the spoken language
        and pick the most probable one among the configured set, so output is
        never decoded in an unconfigured language. Returns None (full
        auto-detect) only if detection fails.
        """
        langs = normalize_language_codes(getattr(self.config, "task_languages", ["en"]))
        if len(langs) == 1:
            return langs[0]
        try:
            detected, prob, all_probs = self._model.detect_language(audio)
            probs = dict(all_probs) if all_probs else {}
            if not probs:
                return detected if detected in langs else langs[0]
            best = max(langs, key=lambda lang: float(probs.get(lang, 0.0)))
            logger.debug(
                f"Language detection: raw={detected}({prob:.2f}) restricted->{best}"
                f"({float(probs.get(best, 0.0)):.2f}) allowed={langs}"
            )
            return best
        except Exception as e:
            logger.warning(f"Restricted language detection failed ({e}); using auto-detect")
            return None

    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> TranscriptionResult:
        if not self.is_loaded():
            self.load()

        start_time = time.time()
        audio_duration = len(audio) / self.sample_rate

        try:
            with self._lock:
                beam_size = max(1, int(beam_size_override)) if beam_size_override else max(1, int(getattr(self.config, "beam_size", 1)))
                best_of = max(1, int(getattr(self.config, "best_of", 1)))
                use_vad = vad_filter_override if vad_filter_override is not None else self.config.vad_filter
                language = self._select_language(audio)
                if language and language != "en":
                    # Greedy decoding disproportionately degrades non-English
                    # output on the smaller models; widen the beam for quality.
                    beam_size = max(beam_size, max(1, int(getattr(self.config, "non_english_beam_size", 5))))
                    # Learned context prompts are English-biased and steer
                    # non-English decodes toward transliteration. Swap in the
                    # per-language code-switch seed (if configured) so embedded
                    # English terms stay in Latin script.
                    prompts = getattr(self.config, "mixed_language_prompts", None) or {}
                    initial_prompt = prompts.get(language) or None
                    print(f"[ASR] Decoding language: {language} (beam {beam_size}, seed prompt: {'yes' if initial_prompt else 'no'})")
                kwargs: Dict[str, Any] = {
                    "language": language,
                    "beam_size": beam_size,
                    "best_of": max(best_of, beam_size),
                    "temperature": float(getattr(self.config, "temperature", 0.0)),
                    "condition_on_previous_text": bool(getattr(self.config, "condition_on_previous_text", False)),
                    "without_timestamps": True,
                    "vad_filter": use_vad,
                }
                if use_vad:
                    kwargs["vad_parameters"] = {
                        "threshold": 0.35,
                        "min_speech_duration_ms": 150,
                        "max_speech_duration_s": 300,
                    }
                if initial_prompt:
                    kwargs["initial_prompt"] = initial_prompt
                segments_iter, info = self._model.transcribe(audio, **kwargs)
        except Exception as exc:
            if self._should_fallback_to_cpu(exc):
                logger.warning("CUDA runtime failure detected (%s). Falling back to CPU and retrying once.", exc)
                self._fallback_to_cpu()
                return self.transcribe(audio, initial_prompt=initial_prompt, beam_size_override=beam_size_override, vad_filter_override=vad_filter_override)
            raise

        segments = []
        text_parts = []

        for seg in segments_iter:
            if seg.text and seg.text.strip():
                text_parts.append(seg.text.strip())
                segments.append(TranscriptionSegment(
                    text=seg.text.strip(),
                    start=seg.start,
                    end=seg.end,
                    confidence=getattr(seg, 'avg_logprob', 1.0),
                ))

        processing_time = time.time() - start_time

        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            segments=segments,
            language=info.language,
            duration=audio_duration,
            processing_time=processing_time,
        )

    def is_loaded(self) -> bool:
        return self._model is not None

    def cleanup(self) -> None:
        with self._lock:
            self._model = None
            logger.info("faster-whisper model cleaned up")
            self._retried_cpu_fallback = False

    def _should_fallback_to_cpu(self, exc: Exception) -> bool:
        if self._retried_cpu_fallback:
            return False
        if str(self.config.device).lower() != "cuda":
            return False
        message = str(exc).lower()
        runtime_markers = [
            "cuda",
            "cudnn",
            "cublas",
            "invalid handle",
            "driver",
            "cannot load symbol",
        ]
        return any(marker in message for marker in runtime_markers)

    def _fallback_to_cpu(self) -> None:
        with self._lock:
            self._model = None
            self.config.device = "cpu"
            self.config.compute_type = "int8"
            self._retried_cpu_fallback = True
            logging.getLogger("voiceflow").warning("asr_runtime_fallback device=cpu compute=int8")
        self.load()


class SonioxBackend(ASRBackend):
    """Cloud backend using the Soniox async STT API.

    Unlike Whisper, Soniox natively supports multilingual and code-switched
    speech: language_hints carry the full configured language set and the
    model transcribes each word in its own language/script.
    """

    BASE_URL = "https://api.soniox.com"

    def __init__(self, config: ModelConfig, sample_rate: int = 16000):
        self.config = config
        self.sample_rate = sample_rate
        self._api_key: Optional[str] = None

    def _resolve_api_key(self) -> str:
        return (
            os.environ.get("SONIOX_API_KEY", "")
            or str(getattr(self.config, "api_key", "") or "")
        ).strip()

    def load(self) -> None:
        key = self._resolve_api_key()
        if not key:
            raise RuntimeError(
                "Soniox backend selected but SONIOX_API_KEY is not set "
                "(env/.env or config soniox_api_key)"
            )
        self._api_key = key
        logger.info(f"Soniox backend ready (model: {self.config.model_id})")

    def is_loaded(self) -> bool:
        return bool(self._api_key)

    def cleanup(self) -> None:
        self._api_key = None

    def _wav_bytes(self, audio: np.ndarray) -> bytes:
        import io
        import wave as wave_mod

        pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
        buf = io.BytesIO()
        with wave_mod.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(self.sample_rate)
            w.writeframes(pcm.tobytes())
        return buf.getvalue()

    def _save_failed_audio(self, audio: np.ndarray) -> Optional[str]:
        """Persist a recording to disk when upload ultimately fails, so the
        audio isn't lost. Returns the saved path, or None if saving failed."""
        try:
            base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
            out_dir = os.path.join(base, "VoiceFlow", "failed_uploads")
            os.makedirs(out_dir, exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            path = os.path.join(out_dir, f"recording_{stamp}.wav")
            with open(path, "wb") as f:
                f.write(self._wav_bytes(audio))
            return path
        except Exception as exc:  # never let saving mask the original error
            logger.warning(f"Could not save failed-upload recording: {exc}")
            return None

    # Transient network conditions worth retrying (connect/read timeouts,
    # dropped connections). Soniox calls go over the public internet, so a
    # single blip must not surface as a hard "error" to the user.
    MAX_ATTEMPTS = 3
    RETRY_BACKOFF = 2.0  # seconds, multiplied by attempt index
    # Uploading a long recording (tens of MB) over a slow link can take a
    # while; a short write timeout is what turned a slow upload into a lost
    # transcription. Give the upload plenty of room before giving up.
    UPLOAD_WRITE_TIMEOUT = 300.0  # seconds for the file-upload body

    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> TranscriptionResult:
        if not self.is_loaded():
            self.load()

        import httpx

        start_time = time.time()
        audio_duration = len(audio) / self.sample_rate
        langs = normalize_language_codes(getattr(self.config, "task_languages", ["en"]))

        # Generous, explicit timeouts: a short-ish connect (fail fast, then
        # retry) with a long write for larger uploads so a slow link does not
        # abort a big recording mid-upload.
        timeout = httpx.Timeout(connect=15.0, read=120.0, write=self.UPLOAD_WRITE_TIMEOUT, pool=30.0)

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                text, language = self._transcribe_once(
                    httpx, audio, langs, timeout, audio_duration
                )
                processing_time = time.time() - start_time
                print(f"[ASR] Soniox: {audio_duration:.1f}s audio in {processing_time:.1f}s (hints: {langs})")
                return TranscriptionResult(
                    text=text,
                    segments=[],
                    language=language,
                    duration=audio_duration,
                    processing_time=processing_time,
                )
            except (httpx.TransportError, TimeoutError) as exc:
                # Transient: connect/read timeout, dropped connection, etc.
                last_exc = exc
                if attempt < self.MAX_ATTEMPTS:
                    delay = self.RETRY_BACKOFF * attempt
                    print(f"[ASR] Soniox network issue (attempt {attempt}/{self.MAX_ATTEMPTS}), retrying in {delay:.0f}s: {type(exc).__name__}")
                    time.sleep(delay)
                    continue
            except httpx.HTTPStatusError as exc:
                # Server returned an error status — don't hammer it. Surface a
                # clean message rather than a raw traceback.
                code = exc.response.status_code
                saved_path = self._save_failed_audio(audio)
                if saved_path:
                    print(f"[ASR] Soniox upload failed (HTTP {code}) - recording saved to: {saved_path}")
                location = f" Recording saved to: {saved_path}" if saved_path else ""
                raise RuntimeError(
                    f"Soniox API returned HTTP {code}. "
                    + ("Check SONIOX_API_KEY." if code in (401, 403) else "Try again shortly.")
                    + location
                ) from exc

        saved_path = self._save_failed_audio(audio)
        if saved_path:
            print(f"[ASR] Soniox upload failed - recording saved to: {saved_path}")
        location = f" Recording saved to: {saved_path}" if saved_path else ""
        raise RuntimeError(
            "Soniox could not be reached after "
            f"{self.MAX_ATTEMPTS} attempts (check your internet connection). "
            f"Last error: {type(last_exc).__name__ if last_exc else 'unknown'}.{location}"
        ) from last_exc

    def transcribe_from_disk(self, audio: np.ndarray) -> "tuple[str, str]":
        """Re-transcribe a recording that was previously saved to disk after an
        upload failure.

        Behaves like ``transcribe`` but never re-saves the audio on failure
        (the WAV already exists in ``failed_uploads``), so a retry cannot spawn
        duplicate files. Returns ``(text, language)``; raises on failure so the
        caller can leave the WAV in place for a later attempt.
        """
        if not self.is_loaded():
            self.load()
        import httpx

        audio_duration = len(audio) / self.sample_rate
        langs = normalize_language_codes(getattr(self.config, "task_languages", ["en"]))
        timeout = httpx.Timeout(connect=15.0, read=180.0, write=self.UPLOAD_WRITE_TIMEOUT, pool=30.0)

        last_exc: Optional[Exception] = None
        for attempt in range(1, self.MAX_ATTEMPTS + 1):
            try:
                return self._transcribe_once(httpx, audio, langs, timeout, audio_duration)
            except (httpx.TransportError, TimeoutError) as exc:
                last_exc = exc
                if attempt < self.MAX_ATTEMPTS:
                    time.sleep(self.RETRY_BACKOFF * attempt)
                    continue
        raise RuntimeError(
            f"Soniox retry failed after {self.MAX_ATTEMPTS} attempts: "
            f"{type(last_exc).__name__ if last_exc else 'unknown'}"
        ) from last_exc

    def _transcribe_once(self, httpx, audio, langs, timeout, audio_duration):
        """One full upload → transcribe → fetch → cleanup cycle."""
        headers = {"Authorization": f"Bearer {self._api_key}"}
        file_id = None
        transcription_id = None
        with httpx.Client(base_url=self.BASE_URL, headers=headers, timeout=timeout) as client:
            try:
                resp = client.post(
                    "/v1/files",
                    files={"file": ("voiceflow.wav", self._wav_bytes(audio), "audio/wav")},
                )
                resp.raise_for_status()
                file_id = resp.json()["id"]

                resp = client.post(
                    "/v1/transcriptions",
                    json={
                        "model": self.config.model_id,
                        "file_id": file_id,
                        "language_hints": langs,
                        "enable_language_identification": True,
                    },
                )
                resp.raise_for_status()
                transcription_id = resp.json()["id"]

                data: Dict[str, Any] = {}
                status = "processing"
                deadline = time.time() + max(30.0, min(120.0, audio_duration * 3.0 + 30.0))
                while time.time() < deadline:
                    resp = client.get(f"/v1/transcriptions/{transcription_id}")
                    resp.raise_for_status()
                    data = resp.json()
                    status = str(data.get("status", ""))
                    if status in ("completed", "error"):
                        break
                    time.sleep(0.4)
                if status == "error":
                    raise RuntimeError(f"Soniox transcription failed: {data.get('error_message') or data}")
                if status != "completed":
                    raise TimeoutError("Soniox transcription timed out")

                resp = client.get(f"/v1/transcriptions/{transcription_id}/transcript")
                resp.raise_for_status()
                tdata = resp.json()
                tokens = tdata.get("tokens") or []
                text = "".join(str(t.get("text", "")) for t in tokens).strip()
                if not text:
                    text = str(tdata.get("text", "") or "").strip()

                lang_counts: Dict[str, int] = {}
                for t in tokens:
                    token_lang = t.get("language")
                    if token_lang:
                        lang_counts[token_lang] = lang_counts.get(token_lang, 0) + 1
                language = max(lang_counts, key=lang_counts.get) if lang_counts else (langs[0] if langs else "en")
                return text, language
            finally:
                # Don't leave audio or transcripts on the service.
                for path in (
                    f"/v1/transcriptions/{transcription_id}" if transcription_id else None,
                    f"/v1/files/{file_id}" if file_id else None,
                ):
                    if path:
                        try:
                            client.delete(path)
                        except Exception:
                            pass


class WhisperXBackend(ASRBackend):
    """Backend using WhisperX (advanced features)"""

    def __init__(self, config: ModelConfig, sample_rate: int = 16000,
                 enable_diarization: bool = False, enable_word_timestamps: bool = True):
        self.config = config
        self.sample_rate = sample_rate
        self.enable_diarization = enable_diarization and config.supports_diarization
        self.enable_word_timestamps = enable_word_timestamps and config.supports_word_timestamps
        self._model = None
        self._align_model = None
        self._diarize_model = None
        self._lock = threading.RLock()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return

            logger.info(f"Loading WhisperX model: {self.config.model_id}")
            start_time = time.time()

            try:
                import whisperx

                # Main transcription model
                self._model = whisperx.load_model(
                    self.config.model_id,
                    device=self.config.device,
                    compute_type=self.config.compute_type,
                    language="en",
                )

                # Alignment model for word-level timestamps
                if self.enable_word_timestamps:
                    try:
                        self._align_model, self._align_metadata = whisperx.load_align_model(
                            language_code="en",
                            device=self.config.device,
                        )
                    except Exception as e:
                        logger.warning(f"Failed to load alignment model: {e}")
                        self._align_model = None

                # Diarization model
                if self.enable_diarization:
                    try:
                        self._diarize_model = whisperx.DiarizationPipeline(
                            device=self.config.device,
                        )
                    except Exception as e:
                        logger.warning(f"Failed to load diarization model: {e}")
                        self._diarize_model = None

                load_time = time.time() - start_time
                logger.info(f"WhisperX models loaded in {load_time:.2f}s")

            except ImportError:
                logger.error("WhisperX not installed. Install with: pip install whisperx")
                raise
            except Exception as e:
                logger.error(f"Failed to load WhisperX: {e}")
                self._model = None
                raise

    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> TranscriptionResult:
        if not self.is_loaded():
            self.load()

        start_time = time.time()
        audio_duration = len(audio) / self.sample_rate

        import whisperx

        with self._lock:
            # Basic transcription
            result = self._model.transcribe(audio, batch_size=16, language="en")

            # Word-level alignment
            if self.enable_word_timestamps and self._align_model and result.get("segments"):
                try:
                    result = whisperx.align(
                        result["segments"],
                        self._align_model,
                        self._align_metadata,
                        audio,
                        self.config.device,
                        return_char_alignments=False,
                    )
                except Exception as e:
                    logger.warning(f"Alignment failed: {e}")

            # Speaker diarization
            speaker_count = 0
            if self.enable_diarization and self._diarize_model and result.get("segments"):
                try:
                    diarize_segments = self._diarize_model(audio)
                    result = whisperx.assign_word_speakers(diarize_segments, result)
                    speakers = set()
                    for seg in result.get("segments", []):
                        if seg.get("speaker"):
                            speakers.add(seg["speaker"])
                    speaker_count = len(speakers)
                except Exception as e:
                    logger.warning(f"Diarization failed: {e}")

        # Convert to our format
        segments = []
        text_parts = []
        all_words = []

        for seg in result.get("segments", []):
            if seg.get("text", "").strip():
                text_parts.append(seg["text"].strip())

                # Collect words for this segment
                seg_words = None
                if seg.get("words"):
                    seg_words = [
                        {
                            "text": word.get("word", ""),
                            "start": word.get("start", 0.0),
                            "end": word.get("end", 0.0),
                            "confidence": word.get("score", 1.0),
                        }
                        for word in seg["words"]
                    ]
                    all_words.extend(seg_words)

                segments.append(TranscriptionSegment(
                    text=seg["text"].strip(),
                    start=seg.get("start", 0.0),
                    end=seg.get("end", audio_duration),
                    speaker=seg.get("speaker"),
                    confidence=seg.get("score", 1.0),
                    words=seg_words,
                ))

        # Note: all_words collection removed from inner loop (handled above)
        # Remove old word collection code that followed
        processing_time = time.time() - start_time

        return TranscriptionResult(
            text=" ".join(text_parts).strip(),
            segments=segments,
            language=result.get("language", "en"),
            duration=audio_duration,
            processing_time=processing_time,
            words=all_words if all_words else None,
            speaker_count=speaker_count,
        )

    def is_loaded(self) -> bool:
        return self._model is not None

    def cleanup(self) -> None:
        with self._lock:
            self._model = None
            self._align_model = None
            self._diarize_model = None
            logger.info("WhisperX models cleaned up")


class VoxtralBackend(ASRBackend):
    """Backend using Voxtral (Mistral AI's speech model)"""

    def __init__(self, config: ModelConfig, sample_rate: int = 16000):
        self.config = config
        self.sample_rate = sample_rate
        self._model = None
        self._processor = None
        self._lock = threading.RLock()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return

            logger.info(f"Loading Voxtral model: {self.config.model_id}")
            start_time = time.time()

            try:
                import torch
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

                # Determine device and dtype
                device = self.config.device
                if device == "cpu":
                    torch_dtype = torch.float32
                else:
                    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                    device = "cuda" if torch.cuda.is_available() else "cpu"

                # Load processor
                self._processor = AutoProcessor.from_pretrained(self.config.model_id)

                # Load model
                self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
                    self.config.model_id,
                    torch_dtype=torch_dtype,
                    low_cpu_mem_usage=True,
                    use_safetensors=True,
                )
                self._model.to(device)
                self._device = device
                self._torch_dtype = torch_dtype

                load_time = time.time() - start_time
                logger.info(f"Voxtral model loaded in {load_time:.2f}s on {device}")

            except ImportError:
                logger.error("transformers not installed. Install with: pip install transformers accelerate")
                raise
            except Exception as e:
                logger.error(f"Failed to load Voxtral: {e}")
                self._model = None
                raise

    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> TranscriptionResult:
        if not self.is_loaded():
            self.load()

        import torch

        start_time = time.time()
        audio_duration = len(audio) / self.sample_rate

        with self._lock:
            # Prepare input
            input_features = self._processor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
            ).input_features.to(self._device, dtype=self._torch_dtype)

            # Generate transcription
            with torch.no_grad():
                predicted_ids = self._model.generate(input_features)

            # Decode
            text = self._processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True,
            )[0].strip()

        processing_time = time.time() - start_time

        return TranscriptionResult(
            text=text,
            language="en",
            duration=audio_duration,
            processing_time=processing_time,
        )

    def is_loaded(self) -> bool:
        return self._model is not None

    def cleanup(self) -> None:
        with self._lock:
            self._model = None
            self._processor = None
            logger.info("Voxtral model cleaned up")


class ASREngine:
    """Unified ASR Engine supporting multiple backends and models.

    Usage:
        engine = ASREngine(tier=ModelTier.BALANCED)
        engine.load()
        result = engine.transcribe(audio)
        print(result.text)
    """

    def __init__(
        self,
        tier: Optional[ModelTier] = None,
        model_name: Optional[str] = None,
        device: str = "auto",
        compute_type: str = "int8",
        sample_rate: int = 16000,
        enable_diarization: bool = False,
        enable_word_timestamps: bool = True,
        vad_filter: bool = True,
        cpu_threads: int = 0,
        asr_num_workers: int = 1,
        beam_size: int = 1,
        best_of: int = 1,
        temperature: float = 0.0,
        condition_on_previous_text: bool = False,
        languages: Optional[List[str]] = None,
        non_english_beam_size: int = 5,
        mixed_language_prompts: Optional[Dict[str, str]] = None,
    ):
        """Initialize the ASR engine.

        Args:
            tier: Model tier (TINY, QUICK, BALANCED, QUALITY, VOXTRAL)
            model_name: Specific model name (overrides tier)
            languages: Languages to transcribe (ISO codes). A single entry pins
                that language; multiple entries auto-detect among them. Any
                non-English entry routes tiers to multilingual models.
            device: "cpu", "cuda", or "auto"
            compute_type: "int8", "float16", or "float32"
            sample_rate: Audio sample rate (default 16000)
            enable_diarization: Enable speaker diarization
            enable_word_timestamps: Enable word-level timestamps
            vad_filter: Enable backend VAD filtering before decode
            cpu_threads: Number of CPU threads for ctranslate2 (0 = auto)
            asr_num_workers: Number of ctranslate2 workers for model inference
            beam_size: Beam search size (1 keeps greedy fastest path)
            best_of: Number of sampled candidates per segment
            temperature: Decoding temperature (0.0 deterministic)
            condition_on_previous_text: Whether to chain previous text context
        """
        requested_device = str(device or "auto").strip().lower()
        if requested_device not in {"cpu", "cuda", "auto"}:
            requested_device = "auto"

        if requested_device == "auto":
            requested_device = "cuda" if _cuda_runtime_ready() else "cpu"

        if requested_device == "cuda" and not _cuda_runtime_ready():
            logger.warning("CUDA requested but runtime dependencies are missing. Falling back to CPU int8.")
            requested_device = "cpu"

        resolved_compute = str(compute_type or "int8").strip().lower()
        if requested_device == "cuda":
            if resolved_compute in {"int8", "auto", ""}:
                resolved_compute = "float16"
        else:
            if resolved_compute in {"float16", "int8_float16", "int8_bfloat16", "auto", ""}:
                resolved_compute = "int8"

        device = requested_device
        compute_type = resolved_compute

        self.languages = normalize_language_codes(languages)
        multilingual = languages_need_multilingual(self.languages)

        # Determine model to use
        if model_name:
            if multilingual:
                # Swap English-only models for multilingual equivalents.
                model_name = MULTILINGUAL_MODEL_FALLBACKS.get(model_name, model_name)
            if model_name not in MODEL_CONFIGS:
                # Check if it's a valid faster-whisper model
                self.model_config = ModelConfig(
                    name=model_name,
                    model_id=model_name,
                    backend="faster-whisper",
                    device=device,
                    compute_type=compute_type,
                )
            else:
                self.model_config = MODEL_CONFIGS[model_name]
        elif tier:
            model_key = resolve_tier_model_key(tier, device, multilingual=multilingual)
            self.model_config = MODEL_CONFIGS[model_key]
        else:
            # Default to QUICK tier
            self.model_config = MODEL_CONFIGS[resolve_tier_model_key(ModelTier.QUICK, device, multilingual=multilingual)]

        # Update device and compute type
        self.model_config.device = device
        self.model_config.compute_type = compute_type
        self.model_config.task_languages = list(self.languages)
        self.model_config.non_english_beam_size = max(1, int(non_english_beam_size))
        self.model_config.mixed_language_prompts = dict(mixed_language_prompts or {})
        self.model_config.vad_filter = vad_filter
        self.model_config.cpu_threads = cpu_threads
        self.model_config.asr_num_workers = asr_num_workers
        self.model_config.beam_size = max(1, int(beam_size))
        self.model_config.best_of = max(1, int(best_of))
        self.model_config.temperature = float(temperature)
        self.model_config.condition_on_previous_text = bool(condition_on_previous_text)

        self.sample_rate = sample_rate
        self.enable_diarization = enable_diarization
        self.enable_word_timestamps = enable_word_timestamps

        # Create backend
        self._backend: Optional[ASRBackend] = None
        self._create_backend()

        # Statistics
        self.transcription_count = 0
        self.total_processing_time = 0.0
        self.total_audio_duration = 0.0

        logger.info(
            f"ASR Engine initialized - model: {self.model_config.name}, "
            f"backend: {self.model_config.backend}, device: {device}"
        )
        logging.getLogger("voiceflow").info(
            "asr_engine_initialized model=%s model_id=%s backend=%s device=%s compute=%s",
            self.model_config.name,
            self.model_config.model_id,
            self.model_config.backend,
            self.model_config.device,
            self.model_config.compute_type,
        )

    def _create_backend(self) -> None:
        """Create the appropriate backend"""
        backend_type = self.model_config.backend

        if backend_type == "faster-whisper":
            self._backend = FasterWhisperBackend(self.model_config, self.sample_rate)
        elif backend_type == "soniox":
            self._backend = SonioxBackend(self.model_config, self.sample_rate)
        elif backend_type == "whisperx":
            self._backend = WhisperXBackend(
                self.model_config,
                self.sample_rate,
                self.enable_diarization,
                self.enable_word_timestamps,
            )
        elif backend_type == "voxtral":
            self._backend = VoxtralBackend(self.model_config, self.sample_rate)
        else:
            raise ValueError(f"Unknown backend: {backend_type}")

    def load(self) -> None:
        """Load the model"""
        if self._backend:
            self._backend.load()

    def is_loaded(self) -> bool:
        """Check if model is loaded"""
        return self._backend is not None and self._backend.is_loaded()

    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> TranscriptionResult:
        """Transcribe audio data.

        Args:
            audio: Audio data as numpy array (float32, 16kHz mono)
            initial_prompt: Optional text to condition the model on (improves continuity)
            beam_size_override: Override beam size for this call only
            vad_filter_override: Override VAD filter setting for this call only

        Returns:
            TranscriptionResult with text and metadata
        """
        if audio is None or audio.size == 0:
            return TranscriptionResult(text="", duration=0.0, processing_time=0.0)

        # Basic validation
        audio_duration = len(audio) / self.sample_rate
        if audio_duration < 0.1:
            logger.debug("Audio too short (<0.1s), skipping")
            return TranscriptionResult(text="", duration=audio_duration, processing_time=0.0)

        # Check for silence
        energy = np.mean(audio ** 2)
        if energy < 1e-8:
            logger.debug("Audio too quiet, skipping")
            return TranscriptionResult(text="", duration=audio_duration, processing_time=0.0)

        # Transcribe
        result = self._backend.transcribe(audio, initial_prompt=initial_prompt, beam_size_override=beam_size_override, vad_filter_override=vad_filter_override)

        # Update statistics
        self.transcription_count += 1
        self.total_processing_time += result.processing_time
        self.total_audio_duration += result.duration

        # Log performance
        if result.duration > 0:
            rtf = result.processing_time / result.duration
            logger.debug(f"Transcribed {result.duration:.2f}s in {result.processing_time:.2f}s "
                        f"(RTF: {rtf:.2f}, speed: {1/rtf:.1f}x realtime)")

        return result

    def transcribe_simple(self, audio: np.ndarray) -> str:
        """Simple transcription returning just text"""
        return self.transcribe(audio).text

    def get_stats(self) -> Dict[str, Any]:
        """Get performance statistics"""
        avg_processing = self.total_processing_time / max(self.transcription_count, 1)
        avg_duration = self.total_audio_duration / max(self.transcription_count, 1)
        avg_rtf = avg_processing / max(avg_duration, 0.001)

        return {
            "model": self.model_config.name,
            "model_id": self.model_config.model_id,
            "backend": self.model_config.backend,
            "device": self.model_config.device,
            "transcription_count": self.transcription_count,
            "total_processing_time": self.total_processing_time,
            "total_audio_duration": self.total_audio_duration,
            "avg_processing_time": avg_processing,
            "avg_realtime_factor": avg_rtf,
            "avg_speed": 1 / max(avg_rtf, 0.001),
            "model_loaded": self.is_loaded(),
        }

    def switch_model(
        self,
        tier: Optional[ModelTier] = None,
        model_name: Optional[str] = None,
    ) -> None:
        """Switch to a different model"""
        # Cleanup current backend
        self.cleanup()

        # Update model config
        languages = getattr(self, "languages", ["en"])
        multilingual = languages_need_multilingual(languages)
        if model_name:
            if multilingual:
                model_name = MULTILINGUAL_MODEL_FALLBACKS.get(model_name, model_name)
            if model_name in MODEL_CONFIGS:
                self.model_config = MODEL_CONFIGS[model_name]
            else:
                self.model_config = ModelConfig(
                    name=model_name,
                    model_id=model_name,
                    backend="faster-whisper",
                    device=self.model_config.device,
                    compute_type=self.model_config.compute_type,
                )
        elif tier:
            model_key = resolve_tier_model_key(tier, self.model_config.device, multilingual=multilingual)
            self.model_config = MODEL_CONFIGS[model_key]
        self.model_config.task_languages = list(languages)

        # Create new backend
        self._create_backend()
        logger.info(f"Switched to model: {self.model_config.name}")

    def cleanup(self) -> None:
        """Clean up resources"""
        if self._backend:
            self._backend.cleanup()
            self._backend = None

    @staticmethod
    def list_models() -> Dict[str, Dict[str, Any]]:
        """List all available models"""
        return {
            name: {
                "name": config.name,
                "model_id": config.model_id,
                "backend": config.backend,
                "description": config.description,
                "size_mb": config.size_mb,
                "languages": config.languages,
                "supports_diarization": config.supports_diarization,
                "supports_word_timestamps": config.supports_word_timestamps,
            }
            for name, config in MODEL_CONFIGS.items()
        }

    @staticmethod
    def list_tiers() -> Dict[str, str]:
        """List model tiers with descriptions"""
        return {
            "tiny": "Fastest, lowest accuracy - good for testing",
            "quick": "Adaptive quick tier: small.en on CPU, distil-large-v3 on CUDA",
            "balanced": "Distil-Large-v3.5: Best speed/quality (recommended)",
            "quality": "Large-v3: Highest accuracy, slower",
            "voxtral": "Voxtral-3B: Mistral's new model, beats Whisper",
        }


# Backwards compatibility aliases
class ModernWhisperASR(ASREngine):
    """Backwards compatible alias for existing code"""

    def __init__(self, cfg):
        # Extract settings from legacy Config object
        device = getattr(cfg, 'device', 'auto')
        compute_type = getattr(cfg, 'compute_type', 'int8')
        model_name = getattr(cfg, 'model_name', 'tiny.en')
        model_tier = getattr(cfg, 'model_tier', None)
        sample_rate = getattr(cfg, 'sample_rate', 16000)
        vad_filter = getattr(cfg, 'vad_filter', False)
        cpu_threads = getattr(cfg, 'cpu_threads', 0)
        asr_num_workers = getattr(cfg, 'asr_num_workers', 1)
        beam_size = getattr(cfg, 'beam_size', 1)
        temperature = getattr(cfg, 'temperature', 0.0)
        condition_on_previous_text = getattr(cfg, 'condition_on_previous_text', False)
        languages = getattr(cfg, 'languages', None)
        if not languages:
            legacy_language = getattr(cfg, 'language', None)
            languages = [legacy_language] if legacy_language else ["en"]
        non_english_beam_size = getattr(cfg, 'non_english_beam_size', 5)
        mixed_language_prompts = getattr(cfg, 'mixed_language_prompts', None)

        # Cloud backend selection: env VOICEFLOW_TRANSCRIBER wins over config.
        transcriber_pref = str(
            os.environ.get("VOICEFLOW_TRANSCRIBER", "")
            or getattr(cfg, "asr_backend", "")
            or "local"
        ).strip().lower()
        soniox_api_key = (
            os.environ.get("SONIOX_API_KEY", "")
            or str(getattr(cfg, "soniox_api_key", "") or "")
        ).strip()
        if transcriber_pref == "soniox":
            if soniox_api_key:
                model_name = "soniox"
                model_tier = None
                print("[ASR] Using Soniox cloud transcriber (multilingual/code-switch)")
            else:
                print("[ASR] Soniox selected but SONIOX_API_KEY is missing; using local models")
        force_cpu = str(os.environ.get("VOICEFLOW_FORCE_CPU", "")).strip().lower() in {"1", "true", "yes"}
        gpu_enabled = bool(getattr(cfg, "enable_gpu_acceleration", True))

        device_normalized = str(device or "auto").strip().lower()
        if not force_cpu and gpu_enabled and device_normalized == "cpu":
            # Respect legacy "cpu" config values while still allowing automatic CUDA promotion
            # when users opt in to GPU acceleration.
            device = "auto"

        # If model_tier is specified, use it to select the model
        tier = None
        if model_tier:
            tier_map = {
                'tiny': ModelTier.TINY,
                'quick': ModelTier.QUICK,
                'balanced': ModelTier.BALANCED,
                'quality': ModelTier.QUALITY,
                'voxtral': ModelTier.VOXTRAL,
            }
            tier = tier_map.get(model_tier.lower())

        if tier:
            super().__init__(
                tier=tier,
                device=device,
                compute_type=compute_type,
                sample_rate=sample_rate,
                vad_filter=vad_filter,
                cpu_threads=cpu_threads,
                asr_num_workers=asr_num_workers,
                beam_size=beam_size,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                languages=languages,
                non_english_beam_size=non_english_beam_size,
                mixed_language_prompts=mixed_language_prompts,
            )
            logger.info(f"Using model tier '{model_tier}' -> {self.model_config.name}")
        else:
            super().__init__(
                model_name=model_name,
                device=device,
                compute_type=compute_type,
                sample_rate=sample_rate,
                vad_filter=vad_filter,
                cpu_threads=cpu_threads,
                asr_num_workers=asr_num_workers,
                beam_size=beam_size,
                temperature=temperature,
                condition_on_previous_text=condition_on_previous_text,
                languages=languages,
                non_english_beam_size=non_english_beam_size,
                mixed_language_prompts=mixed_language_prompts,
            )
        if getattr(self.model_config, "backend", "") == "soniox" and soniox_api_key:
            self.model_config.api_key = soniox_api_key
        self.cfg = cfg

        # Session tracking for legacy compatibility
        self.session_start_time = time.time()
        self.session_transcription_count = 0
        self.vad_fallback_triggered = False

    def transcribe(self, audio: np.ndarray, initial_prompt: Optional[str] = None, beam_size_override: Optional[int] = None, vad_filter_override: Optional[bool] = None) -> str:
        """Legacy interface returning just text"""
        self.session_transcription_count += 1
        # Call parent's transcribe method and extract text
        result = ASREngine.transcribe(self, audio, initial_prompt=initial_prompt, beam_size_override=beam_size_override, vad_filter_override=vad_filter_override)
        return result.text

    def get_clean_statistics(self) -> dict:
        """Get session statistics (legacy compatibility)"""
        session_duration = time.time() - self.session_start_time
        avg_speed = 0.0

        if self.total_processing_time > 0:
            avg_speed = self.total_audio_duration / self.total_processing_time

        return {
            'session_transcription_count': self.session_transcription_count,
            'transcription_count': self.transcription_count,
            'session_duration_seconds': session_duration,
            'total_audio_duration': self.total_audio_duration,
            'total_processing_time': self.total_processing_time,
            'average_speed_factor': avg_speed,
            'buffer_state_isolated': True,
            'vad_fallback_triggered': self.vad_fallback_triggered,
            'model_loaded': self.is_loaded(),
        }

    def get_statistics(self) -> dict:
        """Alias for get_clean_statistics"""
        return self.get_clean_statistics()

    def reset_session(self):
        """Reset session statistics"""
        self.session_transcription_count = 0
        self.session_start_time = time.time()
        self.total_audio_duration = 0.0
        self.total_processing_time = 0.0


# Also alias for other legacy names
BufferSafeWhisperASR = ModernWhisperASR
WhisperASR = ModernWhisperASR
EnhancedWhisperASR = ModernWhisperASR
