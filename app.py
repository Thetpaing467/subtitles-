"""Nara TTS + Voice clone (VoxCPM2) — CPU Space version (ZeroGPU မလိုတော့ပါ)

စာရှည်ကို အလိုအလျောက် ခွဲပြီး အသံတစ်ခုတည်း ပြန်ဆက်ပေးတယ် (ဇာတ်လမ်း narration အတွက်)။
"""
import os

# CPU သီးသန့် — torch ကို import မလုပ်ခင် CUDA ကို ပိတ်
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import gradio as gr
import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download

THREADS = int(os.environ.get("NARA_THREADS", "4"))
torch.set_num_threads(THREADS)

REPO_ID = "YeeNyunn/nara-mini-v1"
MODEL_DIR = os.path.abspath(os.environ.get("NARA_MODEL_DIR", "nara-mini-v1"))
MAX_TOKENS = 508
VOICES = {
    "Thazin": "thazin",
    "Shoon": "shoon",
    "Ko Banyar": "ko-banyar",
    "Htet Myat": "htet-myat",
}
SR = 24000


def ensure_model():
    if os.path.isfile(os.path.join(MODEL_DIR, "synthesize.py")):
        return
    snapshot_download(
        repo_id=REPO_ID, local_dir=MODEL_DIR,
        allow_patterns=["synthesize.py", "requirements.txt", "config.json",
                        "inference_config.json", "frontend/*", "onnx/*/*"],
    )


ensure_model()

_LOCK = threading.Lock()
_ENGINES = {}
_MODULE = None


def get_engine(voice_id):
    global _MODULE
    with _LOCK:
        if _MODULE is None:
            if MODEL_DIR not in sys.path:
                sys.path.insert(0, MODEL_DIR)
            spec = importlib.util.spec_from_file_location(
                "_nara_frontend", os.path.join(MODEL_DIR, "synthesize.py"))
            _MODULE = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(_MODULE)
        if voice_id not in _ENGINES:
            vdir = Path(MODEL_DIR) / "onnx" / voice_id
            meta = json.loads((vdir / "voice.json").read_text(encoding="utf-8"))
            opt = ort.SessionOptions()
            opt.intra_op_num_threads = THREADS
            opt.inter_op_num_threads = 1
            opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            prov = ["CPUExecutionProvider"]
            _ENGINES[voice_id] = {
                "meta": meta,
                "enc": ort.InferenceSession(str(vdir / "encoder.onnx"), opt, providers=prov),
                "dec": ort.InferenceSession(str(vdir / "decoder.onnx"), opt, providers=prov),
            }
        return _ENGINES[voice_id]


class TokenLimit(Exception):
    pass


def synth_piece(eng, piece):
    """Nara frontend piece တစ်ခုကို အသံထုတ်။ token ၅၀၈ ကျော်ရင် TokenLimit။"""
    m, meta = _MODULE, eng["meta"]
    chars = m.phonemize(m.to_tokens(m.prepare_names(piece)))
    tokens = [meta["vocab"][c] for c in chars if c in meta["vocab"]]
    if not tokens:
        return None
    if len(tokens) > MAX_TOKENS:
        raise TokenLimit(piece)
    idx = int(np.argmin(np.abs(np.asarray(meta["centers"]) - len(tokens))))
    style = np.asarray([meta["styles"][idx]], dtype=np.float32)
    dur, pros, enc = eng["enc"].run(
        ["durations", "prosody", "text"],
        {"tokens": np.asarray([[0, *tokens, 0]], dtype=np.int64), "style": style})
    if dur.min() < 1 or not 1 <= dur.sum() <= 20000:
        raise ValueError("Duration မမှန်ပါ")
    samples = eng["dec"].run(None, {
        "prosody": np.repeat(pros, dur[0], axis=2),
        "text": np.repeat(enc, dur[0], axis=2),
        "style": style})[0].reshape(-1)
    if samples.size < 2400 or not np.isfinite(samples).all():
        raise ValueError("Audio မမှန်ပါ")
    return samples


def split_smaller(piece):
    """ရှည်လွန်းတဲ့ အပိုင်းကို ၊ နဲ့ အရင်ခွဲ၊ မရရင် space၊ အဲဒါလည်း မရရင် အလယ်ကဖြတ်။"""
    parts = [p.strip() for p in re.split(r"(?<=၊)|(?<=,)", piece) if p.strip()]
    if len(parts) > 1:
        mid = len(parts) // 2
        return ["".join(parts[:mid]), "".join(parts[mid:])]
    words = piece.split()
    if len(words) > 1:
        mid = len(words) // 2
        return [" ".join(words[:mid]), " ".join(words[mid:])]
    mid = len(piece) // 2
    return [piece[:mid], piece[mid:]] if mid else [piece]


def synth_safe(eng, piece, out, depth=0):
    try:
        s = synth_piece(eng, piece)
        if s is not None:
            out.append(s)
    except TokenLimit:
        halves = split_smaller(piece)
        if depth > 12 or len(halves) < 2 or not all(halves):
            raise ValueError("ဖြတ်လို့မရတဲ့ စာကြောင်း ရှည်လွန်းနေတယ်")
        for h in halves:
            synth_safe(eng, h, out, depth + 1)


def split_sentences(text):
    text = text.replace("\r", "\n")
    out = []
    for block in re.split(r"\n+", text):
        for s in re.split(r"(?<=[။!?])\s*", block):
            s = s.strip()
            if s:
                out.append(s)
    return out


def speak_sentence(eng, m, sent):
    chunk = []
    for piece in m.split_speech(m.verbalize(sent)):
        synth_safe(eng, piece, chunk)
        if len(chunk) > 1:
            chunk.append(np.zeros(4800, dtype=np.float32))
    return chunk


def tts(text, voice_name, speed_pct, pause_ms, progress=gr.Progress()):
    text = (text or "").strip()
    if not text:
        raise gr.Error("စာသား ထည့်ပါ")
    eng = get_engine(VOICES[voice_name])
    m = _MODULE
    sentences = split_sentences(text)
    pause = np.zeros(int(SR * float(pause_ms) / 1000.0), dtype=np.float32)
    audio = []
    try:
        for i, sent in enumerate(sentences):
            progress(i / len(sentences), desc=f"အသံထုတ်နေတယ် {i + 1}/{len(sentences)}")
            try:
                chunk = speak_sentence(eng, m, sent)
            except ModuleNotFoundError as ex:
                # English စာလုံး (ဥပမာ "Genre") အတွက် misaki မရှိရင် Latin စာလုံးဖြုတ်ပြီး ပြန်ကြိုးစား
                if "misaki" not in str(ex):
                    raise
                plain = re.sub(r"[A-Za-z][A-Za-z0-9'\-]*", " ", sent)
                plain = re.sub(r"\(\s*\)", "", plain)
                plain = re.sub(r"\s+", " ", plain).strip()
                chunk = speak_sentence(eng, m, plain) if plain else []
            if chunk:
                if audio and pause.size:
                    audio.append(pause)
                audio.append(np.concatenate(chunk))
    except Exception as ex:
        raise gr.Error(f"စာကြောင်း {len(audio) + 1} မှာ မအောင်မြင်ပါ: {str(ex)[:300]}")
    if not audio:
        raise gr.Error("ဖတ်လို့ရတဲ့ စာသား မတွေ့ပါ")

    progress(0.97, desc="mp3 ပြောင်းနေတယ်")
    pcm = (np.clip(np.concatenate(audio), -1, 1) * 32767).astype(np.int16)
    speed = max(0.5, min(2.0, 1.0 + float(speed_pct) / 100.0))
    out = os.path.join(tempfile.mkdtemp(), "nara.mp3")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1",
           "-i", "-"]
    if abs(speed - 1.0) >= 0.01:
        cmd += ["-af", f"atempo={speed:.4f}"]
    cmd += ["-c:a", "libmp3lame", "-b:a", "128k", out]
    r = subprocess.run(cmd, input=pcm.tobytes(), capture_output=True)
    if r.returncode != 0:
        raise gr.Error("mp3 ပြောင်းမရပါ: " + r.stderr.decode("utf-8", "ignore")[-300:])
    progress(1.0, desc="ပြီးပြီ")
    return out


# ----------------------------------------------------------------------
# Voice clone (openbmb/VoxCPM2, Apache-2.0) — CPU
# ----------------------------------------------------------------------
CLONE_REPO = "openbmb/VoxCPM2"
CLONE_BATCH_CHARS = 100     # batch တစ်ခုမှာ ဖတ်မယ့် စာလုံးအရေအတွက် (ခန့်မှန်း)
_CLONE = {"model": None, "error": ""}


def _load_clone():
    if _CLONE["model"] is None:
        import inspect
        from voxcpm import VoxCPM
        kw = {"load_denoiser": False}
        try:
            params = inspect.signature(VoxCPM.from_pretrained).parameters
            # torch.compile အလိုအလျောက် optimize ကို ပိတ် (CPU မှာ မလိုဘူး)
            if "optimize" in params:
                kw["optimize"] = False
            # device parameter ရှိရင် CPU ကို တိုက်ရိုက်ညွှန်
            if "device" in params:
                kw["device"] = "cpu"
        except Exception:
            pass
        _CLONE["model"] = VoxCPM.from_pretrained(CLONE_REPO, **kw)
    return _CLONE["model"]


# Startup မှာ model ကို အရင် load လုပ်ထားတယ် (ပထမဆုံး request မနှေးအောင်)
try:
    _load_clone()
except BaseException:
    import traceback as _tb
    _CLONE["error"] = _tb.format_exc()
    print("VoxCPM2 load မအောင်မြင်ပါ:\n" + _CLONE["error"], flush=True)


def clone_batch(texts, ref_wav, ref_text, cfg, steps):
    import traceback
    try:
        model = _load_clone()
        kw = {"reference_wav_path": ref_wav}
        if ref_text:
            # Ultimate cloning: reference audio + အတိအကျ transcript
            kw.update(prompt_wav_path=ref_wav, prompt_text=ref_text)
        outs = []
        with torch.inference_mode():
            for t in texts:
                wav = model.generate(text=t, cfg_value=float(cfg),
                                     inference_timesteps=int(steps), **kw)
                outs.append(np.asarray(wav, dtype=np.float32).reshape(-1))
        return outs, int(model.tts_model.sample_rate)
    except BaseException as ex:
        print(traceback.format_exc(), flush=True)  # Space Logs မှာ အပြည့်အစုံ ကြည့်လို့ရ
        return f"{type(ex).__name__}: {ex}\n{traceback.format_exc()[-700:]}"


def write_mp3(samples, sr, speed):
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    out = os.path.join(tempfile.mkdtemp(), "clone.mp3")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(sr), "-ac", "1",
           "-i", "-"]
    if abs(speed - 1.0) >= 0.01:
        cmd += ["-af", f"atempo={speed:.4f}"]
    cmd += ["-c:a", "libmp3lame", "-b:a", "128k", out]
    r = subprocess.run(cmd, input=pcm.tobytes(), capture_output=True)
    if r.returncode != 0:
        raise gr.Error("mp3 ပြောင်းမရပါ: " + r.stderr.decode("utf-8", "ignore")[-300:])
    return out


def clone_tts(text, ref_audio, ref_text, cfg, steps, speed_pct, pause_ms,
              progress=gr.Progress()):
    text = (text or "").strip()
    if not text:
        raise gr.Error("စာသား ထည့်ပါ")
    if not ref_audio:
        raise gr.Error("Reference အသံဖိုင် (၅–၁၀ စက္ကန့်) upload လုပ်ပါ")
    if _CLONE["model"] is None:
        return None, "VoxCPM2 model load မရသေးပါ:\n\n" + _CLONE["error"][-1500:]
    # Reference ကို ၁၀ စက္ကန့်အထိပဲ ယူ၊ mono wav ပြောင်း
    ref = os.path.join(tempfile.mkdtemp(), "ref.wav")
    r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", ref_audio, "-t", "10",
                        "-ac", "1", "-ar", "24000", ref], capture_output=True, text=True)
    if r.returncode != 0:
        raise gr.Error("Reference အသံ ဖတ်မရပါ: " + r.stderr[-300:])

    # စာကြောင်းတွေကို ~CLONE_BATCH_CHARS စာလုံးစီ အုပ်စုဖွဲ့
    batches, cur, size = [], [], 0
    for s in split_sentences(text):
        if cur and size + len(s) > CLONE_BATCH_CHARS:
            batches.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += len(s)
    if cur:
        batches.append(cur)

    audio, sr = [], 24000
    i = 0
    try:
        for i, b in enumerate(batches):
            progress(i / len(batches), desc=f"Clone အသံထုတ်နေတယ် {i + 1}/{len(batches)}")
            res = clone_batch(b, ref, (ref_text or "").strip(), cfg, steps)
            if isinstance(res, str):
                raise RuntimeError(res)
            wavs, sr = res
            pause = np.zeros(int(sr * float(pause_ms) / 1000.0), dtype=np.float32)
            for w in wavs:
                if audio and pause.size:
                    audio.append(pause)
                audio.append(w)
    except Exception as ex:
        # Error ကို log box ထဲမှာ အပြည့်အစုံ ပြမယ် (toast က ဖြတ်ပြတတ်လို့)
        return None, f"အပိုင်း {i + 1} မှာ မအောင်မြင်ပါ\n\n{ex}"
    if not audio:
        return None, "အသံ မထွက်ပါ"
    progress(0.97, desc="mp3 ပြောင်းနေတယ်")
    speed = max(0.5, min(2.0, 1.0 + float(speed_pct) / 100.0))
    out = write_mp3(np.concatenate(audio), sr, speed)
    progress(1.0, desc="ပြီးပြီ")
    return out, "✅ ပြီးပြီ"


with gr.Blocks(title="Burmese TTS") as demo:
    gr.Markdown("# 🎙️ Burmese TTS\nNara (offline voices) · Voice clone (VoxCPM2, CPU)")
    with gr.Tab("Nara"):
        text = gr.Textbox(label="မြန်မာစာသား (ဇာတ်လမ်း တစ်ခုလုံး paste လုပ်နိုင်)", lines=12,
                          placeholder="မင်္ဂလာပါ။ ဒီနေ့ ရာသီဥတု ကောင်းပါတယ်။")
        with gr.Row():
            voice = gr.Dropdown(list(VOICES), value="Thazin", label="Voice")
            speed = gr.Slider(-50, 100, value=0, step=5, label="အမြန်နှုန်း %")
            pause_ms = gr.Slider(0, 1500, value=300, step=50, label="စာကြောင်းကြား ရပ်ချိန် (ms)")
        btn = gr.Button("🔊 အသံထုတ်", variant="primary")
        out = gr.Audio(label="ရလဒ် (mp3)", type="filepath")
        btn.click(tts, [text, voice, speed, pause_ms], out)

    with gr.Tab("Voice clone"):
        gr.Markdown("⚠️ ကိုယ့်အသံ ဒါမှမဟုတ် ပိုင်ရှင်ခွင့်ပြုချက်ရထားတဲ့ အသံကိုပဲ သုံးပါ။\n\n"
                    "🐢 CPU မှာ run တာမို့ နှေးပါတယ်။ စာတိုတိုနဲ့ အရင်စမ်းပါ။")
        c_text = gr.Textbox(label="မြန်မာစာသား", lines=12)
        c_ref = gr.Audio(label="Reference အသံ (၅–၁၀ စက္ကန့်၊ ရှင်းရှင်းလင်းလင်း)",
                         type="filepath", sources=["upload", "microphone"])
        c_ref_text = gr.Textbox(
            label="Reference အသံထဲက စကားစာသား (မဖြည့်လည်းရ၊ ဖြည့်ရင် ပိုတူတယ်)", lines=2)
        with gr.Row():
            c_cfg = gr.Slider(1.0, 4.0, value=2.0, step=0.1, label="CFG")
            c_steps = gr.Slider(2, 30, value=4, step=1,
                                label="Inference steps (နည်းရင် မြန်၊ များရင် အရည်အသွေးကောင်း)")
        with gr.Row():
            c_speed = gr.Slider(-50, 100, value=0, step=5, label="အမြန်နှုန်း %")
            c_pause = gr.Slider(0, 1500, value=300, step=50, label="စာကြောင်းကြား ရပ်ချိန် (ms)")
        c_btn = gr.Button("🧬 Clone အသံထုတ်", variant="primary")
        c_out = gr.Audio(label="ရလဒ် (mp3)", type="filepath")
        c_log = gr.Textbox(label="Log / Error", lines=8, interactive=False,
                           value=("Startup load error:\n" + _CLONE["error"][-1200:])
                           if _CLONE["error"] else "")
        c_btn.click(clone_tts,
                    [c_text, c_ref, c_ref_text, c_cfg, c_steps, c_speed, c_pause],
                    [c_out, c_log])

if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0",
                        server_port=int(os.environ.get("PORT", "7860")))
