"""Speech to text with TinyASR (a Rust library), called from Python through ctypes.

ctypes is Python's built-in way to call C functions, much like JNI in Java but with no C code to write.
The functions and their arguments come from tinyasr/include/tinyasr.h.
"""
import ctypes as C
import json
import os

import numpy as np

LIBRARY = os.path.join("tinyasr", "target", "release", "tinyasr.dll")
MODELS = {"en": "en-es-it-pt.tzf", "hi": "hi-mr-ur.tzf"}  # language code -> model file
_loaded = {}


def to_16k_mono(rate, samples):
    """TinyASR needs mono float audio at 16 kHz in [-1, 1]. Gradio gives (rate, numbers)."""
    audio = np.asarray(samples)
    scale = np.iinfo(audio.dtype).max if audio.dtype.kind == "i" else 1.0
    audio = audio.astype(np.float32) / scale
    if audio.ndim == 2:  # stereo -> mono
        audio = audio.mean(axis=1)
    if rate != 16000:  # simple resampling, good enough for speech practice
        new_times = np.arange(int(len(audio) * 16000 / rate)) / 16000
        audio = np.interp(new_times, np.arange(len(audio)) / rate, audio)
    return np.ascontiguousarray(np.clip(audio, -1, 1), dtype=np.float32)


def _library():
    lib = C.CDLL(os.path.abspath(LIBRARY))
    ptr, text, size = C.c_void_p, C.c_char_p, C.c_size_t
    signatures = {  # name: (return type, argument types)
        "tinyasr_load_file": (ptr, [text, text, text, size]),
        "tinyasr_file_new": (ptr, [ptr, text, C.c_uint32, text, size]),
        "tinyasr_file_push": (None, [ptr, C.POINTER(C.c_float), size]),
        "tinyasr_file_finish": (None, [ptr]),
        "tinyasr_file_next": (text, [ptr]),
        "tinyasr_file_free": (None, [ptr]),
    }
    for name, (result, args) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = result, args
    return lib


def transcribe(rate, samples, lang="en"):
    """Return the spoken words as text."""
    audio = to_16k_mono(rate, samples)
    error = C.create_string_buffer(512)
    if lang not in _loaded:  # load each model once
        lib = _library()
        model = lib.tinyasr_load_file(os.path.join("asr_models", MODELS[lang]).encode(),
                                      os.path.join("asr_models", "silero_vad.onnx").encode(), error, len(error))
        if not model:
            raise RuntimeError(error.value.decode())
        _loaded[lang] = (lib, model)
    lib, model = _loaded[lang]
    job = lib.tinyasr_file_new(model, lang.encode(), 0, error, len(error))
    if not job:
        raise RuntimeError(error.value.decode())
    try:
        lib.tinyasr_file_push(job, audio.ctypes.data_as(C.POINTER(C.c_float)), len(audio))
        lib.tinyasr_file_finish(job)
        words = []
        while (piece := lib.tinyasr_file_next(job)) is not None:
            words += [item["text"] for item in json.loads(piece)]
        return " ".join(words).strip()
    finally:
        lib.tinyasr_file_free(job)
