import io
from pathlib import Path
from time import perf_counter

import av
import numpy as np

from app.config import MAX_AUDIO_SECONDS
from app.document import validate_size
from app.schemas import InputError

SAMPLE_RATE = 16000
AUDIO_FORMATS = {
    ".wav": {"wav"},
    ".mp3": {"mp3"},
    ".flac": {"flac"},
    ".ogg": {"ogg"},
    ".opus": {"ogg"},
    ".m4a": {"m4a"},
    ".mp4": {"mp4"},
    ".webm": {"webm"},
}


def decode_audio(filename, data):
    validate_size(data)
    formats = AUDIO_FORMATS.get(Path(filename).suffix.lower())
    if not formats:
        raise InputError("unsupported_audio", "فرمت صوت پشتیبانی نمی‌شود.", 415)

    frames = []
    samples = 0

    def append(resampled):
        nonlocal samples
        for frame in resampled:
            samples += frame.samples
            if samples > SAMPLE_RATE * MAX_AUDIO_SECONDS:
                raise InputError("audio_too_long", "مدت صوت باید حداکثر ۱۸۰ ثانیه باشد.", 413)
            frames.append(frame.to_ndarray().reshape(-1))

    try:
        with av.open(io.BytesIO(data)) as container:
            if not (formats & set(container.format.name.split(","))):
                raise InputError("format_mismatch", "پسوند فایل با نوع واقعی صوت همخوانی ندارد.", 415)
            if not container.streams.audio:
                raise InputError("empty_audio", "فایل فاقد جریان صوتی است.")
            stream = container.streams.audio[0]
            if (
                stream.duration
                and stream.time_base
                and stream.duration * stream.time_base > MAX_AUDIO_SECONDS
            ):
                raise InputError("audio_too_long", "مدت صوت باید حداکثر ۱۸۰ ثانیه باشد.", 413)
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=SAMPLE_RATE)
            for frame in container.decode(stream):
                append(resampler.resample(frame))
            append(resampler.resample(None))
    except (av.error.FFmpegError, OSError, ValueError) as exc:
        raise InputError("unreadable_audio", "فایل صوتی خراب یا ناخواناست.") from exc
    if not frames:
        raise InputError("empty_audio", "فایل فاقد نمونهٔ صوتی است.")
    return np.concatenate(frames)


def transcribe(runtime, filename, data, metrics, pieces):
    started = perf_counter()
    audio = decode_audio(filename, data)
    metrics["audio_decode_ms"] = (perf_counter() - started) * 1000
    metrics["audio_seconds"] = len(audio) / SAMPLE_RATE
    started = perf_counter()
    try:
        for segment in runtime.transcribe(audio):
            if segment.text.strip():
                pieces.append(segment.text.strip())
    finally:
        metrics["transcription_ms"] = (perf_counter() - started) * 1000
