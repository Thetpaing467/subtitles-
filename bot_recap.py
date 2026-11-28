"""Telegram front-end for recap.py (same folder).

Flow:  link / video  ->  Whisper  ->  prompt .txt files  ->  you paste Gemini's answer
       ->  Render (TTS + smart-sync + subtitles + auto split)  ->  videos sent back.

Env: BOT_TOKEN (required) · ALLOWED_IDS="1,2" · MAX_UPLOAD_MB=49 · YT_COOKIES=/path/cookies.txt
     EDGE_TTS_PROXY · BOT_API_URL (local Bot API server, files up to 2 GB)
"""
import asyncio
import glob
import logging
import os
import re
import shutil
import time

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler,
                          ContextTypes, MessageHandler, filters)

import recap

logging.basicConfig(level=logging.INFO)
TOKEN = os.environ["BOT_TOKEN"]
MAX_MB = float(os.environ.get("MAX_UPLOAD_MB", "49"))
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_IDS", "").split(",") if x.strip()}
BASE = os.path.join(os.getcwd(), "work_tg")
os.makedirs(BASE, exist_ok=True)
URL_RE = re.compile(r"https?://\S+")
NUM_LINE = re.compile(r"(?m)^\s*[\[\(#]?\s*\d+\s*[\]\)\.:\-–]")
HEAVY = asyncio.Semaphore(1)            # one heavy job at a time (CPU)

LANGS = {"my": "မြန်မာ", "de": "ဂျာမနီ", "en": "အင်္ဂလိပ်", "es": "စပိန်"}
MODES = {"recap": "Recap", "sub": "စာတန်းသီးသန့်", "subvoice": "စာတန်း + အသံ"}
QUALITY = {720: "720p", 1080: "1080p", 0: "မူရင်း HD"}
SESS = {}


def S(cid):
    return SESS.setdefault(cid, {"lang": "my", "mode": "recap", "quality": 720, "voice": "",
                                 "rate": None, "model": "base", "pdir": "", "state": "idle",
                                 "buf": "", "busy": False, "task": None})


def allowed(update):
    return not ALLOWED or (update.effective_user and update.effective_user.id in ALLOWED)


# ------------------------------------------------------------------ helpers
def code_of(s):
    return "my" if s["mode"] != "recap" else s["lang"]


def voices_for(code):
    v = [x for x, _ in recap.LANG_CONF[code]["edge_voices"] if x != "my-MM-NilarNeural"]
    if code == "my" and "my-MM-ThihaNeural" in v:
        v.remove("my-MM-ThihaNeural")
        v.insert(0, "my-MM-ThihaNeural")
    return v


def cur_voice(s):
    vs = voices_for(code_of(s))
    return s["voice"] if s["voice"] in vs else vs[0]


def cur_rate(s):
    return int(s["rate"]) if s["rate"] is not None else int(recap.LANG_CONF[code_of(s)]["rate"])


def settings_text(s):
    return (f"⚙️ Settings\nဘာသာ: {LANGS[s['lang']]} · Mode: {MODES[s['mode']]}\n"
            f"Quality: {QUALITY[s['quality']]} · Whisper: {s['model']}\n"
            f"Voice: {cur_voice(s)} · မြန်နှုန်း: {cur_rate(s):+d}%")


def settings_kb(s):
    def b(label, data, on):
        return InlineKeyboardButton(("✅ " if on else "") + label, callback_data=data)
    return InlineKeyboardMarkup([
        [b(n, f"lang:{k}", s["lang"] == k) for k, n in LANGS.items()],
        [b(n, f"mode:{k}", s["mode"] == k) for k, n in MODES.items()],
        [b(n, f"q:{k}", s["quality"] == k) for k, n in QUALITY.items()],
        [InlineKeyboardButton("🎙 Voice ပြောင်း", callback_data="voice:next")],
    ])


def hashtags(buf):
    marks = re.findall(r"(?im)^\s*HASHTAGS\s*:\s*(.+?)\s*$", buf or "")
    if not marks:
        return ""
    tags = []
    for t in re.findall(r"(?<!\w)#([A-Za-zÀ-ÖØ-öø-ÿ0-9_\u1000-\u109F]+)", marks[-1]):
        if t.lower() in {"tag1", "tag2", "tag3", "tag4", "tag5", "hashtag"}:
            continue
        if t.lower() not in {x.lower() for x in tags}:
            tags.append(t)
        if len(tags) == 5:
            break
    return " ".join("#" + t for t in tags)


def shrink(path, max_mb):
    if os.path.getsize(path) <= max_mb * 1e6:
        return path
    dur = recap.probe_duration(path)
    v_bps = int(max_mb * 8e6 * 0.93 / dur) - 96000
    if v_bps < 120000:
        raise RuntimeError(f"Video ရှည်လွန်းလို့ {max_mb:g}MB ထဲ မဆန့်ပါ")
    scale = (["-vf", "scale=-2:480"] if v_bps < 600000 else
             ["-vf", "scale=-2:720"] if v_bps < 1200000 else [])
    small = os.path.splitext(path)[0] + "_small.mp4"
    recap.sh(["ffmpeg", "-y", "-loglevel", "error", "-i", path, *scale, "-c:v", "libx264",
              "-preset", "veryfast", "-b:v", str(v_bps), "-maxrate", str(int(v_bps * 1.3)),
              "-bufsize", str(v_bps * 2), "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "96k",
              "-movflags", "+faststart", small])
    return small


def pack(files):
    """Make every file fit Telegram's limit: split long ones, then re-encode if still big."""
    out = []
    for f in files:
        mb = os.path.getsize(f) / 1e6
        if mb <= MAX_MB:
            out.append(f)
            continue
        dur = recap.probe_duration(f)
        seg_min = max(0.5, dur / 60.0 * (MAX_MB * 0.45) / mb)   # last part can be up to 2x
        parts = recap.split_video(f, os.path.splitext(f)[0], seg_min)
        out.extend(shrink(p, MAX_MB) for p in parts)
    return out


async def with_progress(msg, title, func):
    """Run blocking func(cb) in a thread while editing `msg` with a progress bar."""
    st = {"f": 0.0, "l": ""}

    def cb(f, label=None):
        st["f"] = max(0.0, min(float(f), 1.0))
        if label:
            st["l"] = label

    async def ticker():
        last = ""
        while True:
            await asyncio.sleep(5)
            fill = int(20 * st["f"])
            txt = f"{title}\n[{'█' * fill}{'░' * (20 - fill)}] {int(st['f'] * 100)}%  {st['l']}"
            if txt != last:
                last = txt
                try:
                    await msg.edit_text(txt)
                except Exception:
                    pass

    task = asyncio.create_task(ticker())
    try:
        return await asyncio.to_thread(func, cb)
    finally:
        task.cancel()


async def send_videos(message, files):
    n = len(files)
    for i, p in enumerate(files, 1):
        with open(p, "rb") as f:
            await message.reply_video(video=f, supports_streaming=True,
                                      caption=f"Part {i}/{n}" if n > 1 else None,
                                      read_timeout=900, write_timeout=900,
                                      connect_timeout=60, pool_timeout=60)


# ------------------------------------------------------------------ blocking jobs
def prepare(s, cid, source, cb):
    pdir = os.path.join(BASE, str(cid))
    shutil.rmtree(pdir, ignore_errors=True)
    os.makedirs(pdir, exist_ok=True)
    proj = recap.init_project(pdir, source, s["quality"], os.environ.get("YT_COOKIES"),
                              recap.Progress(0.0, 0.2, parent=cb))
    sub_mode = s["mode"] != "recap"
    info = recap.run_transcribe(proj, s["model"], "auto", True, 0, code_of(s),
                                recap.Progress(0.2, 1.0, parent=cb))
    chunks = (recap.build_subtitle_prompt_chunks(proj.units) if sub_mode
              else recap.build_prompt_chunks(proj.units, code_of(s)))
    files = []
    for k, c in enumerate(chunks):
        p = os.path.join(pdir, f"gemini_prompt_part{k + 1:02d}.txt")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(c["text"])
        files.append(p)
    return pdir, info, len(proj.units), files


def apply_text(s, text):
    proj = recap.Project.load(s["pdir"])
    got, missing = recap.apply_translation(proj, text, code_of(s))
    n = len(proj.units)
    return n - len(missing), n, missing


def make_settings(proj, s):
    code = code_of(s)
    st = proj.settings
    st.lang = code
    st.voice = cur_voice(s)
    st.rate, st.tts_workers = cur_rate(s), 8
    st.bgm, st.bgm_vol, st.voice_db, st.duck = "", 0.25, 0.0, True
    st.height, st.aspect, st.fps, st.preset = int(s["quality"]), "9:16", 24, "ultrafast"
    st.max_speed, st.crop, st.flip, st.zoom = 1.25, True, True, 1.0
    st.crop_l = st.crop_r = st.crop_t = st.crop_b = 0.0
    st.crf, st.mirror_every, st.render_workers = 27, 5.0, 4
    st.split, st.split_min = True, 1.03
    st.sub, st.sub_box, st.sub_size, st.sub_pos, st.sub_sweep = True, True, 7.0, 90, True
    st.part_label, st.punch, st.neon = True, False, False
    if s["mode"] != "recap":
        st.crop, st.flip, st.zoom = False, False, 1.0
    return st


def do_render(s, cb):
    proj = recap.Project.load(s["pdir"])
    st = make_settings(proj, s)
    prog = recap.Progress(0.0, 1.0, parent=cb)
    proxy = os.environ.get("EDGE_TTS_PROXY") or None
    texts = [u["my"] for u in proj.units]
    for old in glob.glob(os.path.join(s["pdir"], "final_*.mp4")):
        try:
            os.remove(old)
        except OSError:
            pass
    if s["mode"] == "sub":
        res = recap.render_subtitles_original(proj, st, texts, prog)
        return [res["final"]], res
    if s["mode"] == "subvoice":
        res = recap.render_subtitles_voice_original(proj, st, texts, proxy, prog)
        return [res["final"]], res
    res = recap.run_render(proj, st, proxy, prog)
    out = os.path.join(s["pdir"], f"final_{st.lang}_{int(time.time())}.mp4")
    shutil.copy(res["final"], out)
    parts = recap.split_video(out, os.path.splitext(out)[0], st.split_min)
    if len(parts) > 1:
        for i, p in enumerate(parts, 1):
            try:
                tmp = p + ".label.mp4"
                recap.add_part_label(p, tmp, i)
                os.replace(tmp, p)
            except Exception:
                pass
    return parts, res


# ------------------------------------------------------------------ handlers
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    s = S(update.effective_chat.id)
    await update.message.reply_text(
        "🎙️ Recap Bot\n"
        "1) Mode / ဘာသာ ရွေးပါ (အောက်က ခလုတ်)\n"
        "2) YouTube/TikTok link ပို့ပါ (သို့) video ဖိုင် ပို့ပါ\n"
        "3) Bot က Whisper နဲ့ စာထုတ်ပြီး Gemini prompt .txt ဖိုင်တွေ ပို့မယ်\n"
        "4) Gemini ကို prompt ပေးပြီး ရလဒ်ကို ဒီမှာ paste (သို့) .txt ဖိုင်နဲ့ ပို့ပါ\n"
        "5) ▶️ Render နှိပ်ရင် video ပြန်ရမယ်\n\n"
        "/settings · /rate 45 · /model tiny|base|small · /clear")
    await update.message.reply_text(settings_text(s), reply_markup=settings_kb(s))


async def settings_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if allowed(update):
        s = S(update.effective_chat.id)
        await update.message.reply_text(settings_text(s), reply_markup=settings_kb(s))


async def on_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return
    s = S(q.message.chat_id)
    kind, _, val = (q.data or "").partition(":")
    await q.answer()
    if kind == "render":
        await start_render(q.message, s)
        return
    if s["busy"]:
        await q.answer("လုပ်နေတုန်း — ပြီးမှ ပြောင်းပါ", show_alert=True)
        return
    if kind == "lang":
        s["lang"], s["voice"], s["rate"] = val, "", None
    elif kind == "mode":
        s["mode"], s["voice"], s["rate"] = val, "", None
    elif kind == "q":
        s["quality"] = int(val)
    elif kind == "voice":
        vs = voices_for(code_of(s))
        s["voice"] = vs[(vs.index(cur_voice(s)) + 1) % len(vs)]
    try:
        await q.edit_message_text(settings_text(s), reply_markup=settings_kb(s))
    except Exception:
        pass


async def rate_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    s = S(update.effective_chat.id)
    try:
        s["rate"] = max(-50, min(100, int(ctx.args[0])))
        await update.message.reply_text(f"✅ မြန်နှုန်း {s['rate']:+d}%")
    except Exception:
        await update.message.reply_text("ဥပမာ: /rate 45")


async def model_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    s = S(update.effective_chat.id)
    if ctx.args and ctx.args[0] in ("tiny", "base", "small"):
        s["model"] = ctx.args[0]
        await update.message.reply_text(f"✅ Whisper = {s['model']}")
    else:
        await update.message.reply_text("/model tiny | base | small  (tiny က အမြန်ဆုံး)")


async def clear_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    s = S(update.effective_chat.id)
    if s["busy"]:
        await update.message.reply_text("လုပ်နေတုန်းမို့ ပြီးမှ /clear လုပ်ပါ")
        return
    shutil.rmtree(os.path.join(BASE, str(update.effective_chat.id)), ignore_errors=True)
    s.update(pdir="", state="idle", buf="")
    await update.message.reply_text("🗑️ ရှင်းပြီး")


async def start_job(message, s, source):
    if s["busy"]:
        await message.reply_text("⏳ တစ်ခု လုပ်နေတုန်းပါ၊ ပြီးမှ ပို့ပါ")
        return
    s["busy"] = True
    msg = await message.reply_text("⏳ တန်းစီနေတယ်...")
    try:
        async with HEAVY:
            await msg.edit_text("⏳ Video ယူ + Whisper စာသားထုတ်နေတယ်...")
            pdir, info, n, files = await with_progress(
                msg, "⏳ Video ယူ + Whisper စာသားထုတ်နေတယ်",
                lambda cb: prepare(s, message.chat_id, source, cb))
        s.update(pdir=pdir, state="await_tr", buf="")
        await msg.edit_text(f"✅ {info} · {n} ကြောင်း · Prompt {len(files)} ပိုင်း")
        for p in files:
            with open(p, "rb") as f:
                await message.reply_document(document=f, filename=os.path.basename(p))
        await message.reply_text(
            "📋 အပေါ်က prompt ဖိုင်တစ်ခုချင်းကို ဖွင့်ပြီး စာအားလုံး copy → Gemini ကို paste လုပ်ပါ။\n"
            "ရလဒ် ([0] ... [1] ... ပုံစံ) ကို ဒီ chat ထဲ paste လုပ်ပါ၊ ရှည်ရင် .txt ဖိုင်နဲ့ ပို့ပါ။ "
            "Part အားလုံး ပို့ပြီးရင် ▶️ Render ခလုတ် ပေါ်လာမယ်။")
    except Exception as ex:
        await msg.edit_text("❌ " + str(ex)[:600])
    finally:
        s["busy"] = False


async def apply_later(message, s):
    await asyncio.sleep(2.5)          # wait for the rest of a long pasted text
    try:
        filled, n, missing = await asyncio.to_thread(apply_text, s, s["buf"])
    except Exception as ex:
        await message.reply_text("❌ " + str(ex)[:400])
        return
    if missing:
        shown = ", ".join(map(str, missing[:15]))
        await message.reply_text(f"⚠️ {filled}/{n} ကြောင်း ရပြီ · မပါသေးတာ: {shown}"
                                 f"{' ...' if len(missing) > 15 else ''}\n"
                                 "ကျန်တဲ့ Gemini part ကို ဆက်ပို့ပါ။")
    else:
        kb = InlineKeyboardMarkup([[InlineKeyboardButton("▶️ Render", callback_data="render")]])
        await message.reply_text(f"✅ {n}/{n} ကြောင်း ပြည့်ပြီ", reply_markup=kb)


def feed_translation(message, s, text):
    s["buf"] = (s["buf"] + "\n" + text) if s["buf"] else text
    if s["task"] and not s["task"].done():
        s["task"].cancel()
    s["task"] = asyncio.create_task(apply_later(message, s))


async def start_render(message, s):
    if s["busy"]:
        await message.reply_text("⏳ တစ်ခု လုပ်နေတုန်းပါ")
        return
    if not s["pdir"] or s["state"] != "await_tr":
        await message.reply_text("Video link ကို အရင်ပို့ပါ")
        return
    try:
        filled, n, missing = await asyncio.to_thread(apply_text, s, s["buf"])
    except Exception as ex:
        await message.reply_text("❌ " + str(ex)[:300])
        return
    if missing:
        await message.reply_text(f"⚠️ {filled}/{n} ပဲ ရသေးတယ် · မပါတာ: {missing[:15]}")
        return
    s["busy"] = True
    msg = await message.reply_text("⏳ တန်းစီနေတယ်...")
    try:
        async with HEAVY:
            files, res = await with_progress(msg, "🎬 အသံထုတ် + Video render",
                                             lambda cb: do_render(s, cb))
        files = await asyncio.to_thread(pack, files)
        await msg.edit_text(f"📤 {len(files)} ဖိုင် ပို့နေတယ်... ({res['new_dur']:.0f}s)")
        await send_videos(message, files)
        tags = hashtags(s["buf"])
        if tags:
            await message.reply_text(tags)
        await msg.delete()
    except Exception as ex:
        await msg.edit_text("❌ " + str(ex)[:600])
    finally:
        s["busy"] = False


async def render_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if allowed(update):
        await start_render(update.message, S(update.effective_chat.id))


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    s = S(update.effective_chat.id)
    text = update.message.text or ""
    if s["state"] == "await_tr" and NUM_LINE.search(text):
        feed_translation(update.message, s, text)
        return
    m = URL_RE.search(text)
    if m:
        await start_job(update.message, s, m.group(0))
    else:
        await update.message.reply_text("Video link ပို့ပါ (/start)")


async def on_file(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return
    s = S(update.effective_chat.id)
    msg = update.message
    doc = msg.document
    if doc and ((doc.file_name or "").lower().endswith((".txt", ".md")) or doc.mime_type == "text/plain"):
        f = await doc.get_file()
        raw = bytes(await f.download_as_bytearray())
        text = raw.decode("utf-8-sig", "ignore")
        if s["state"] == "await_tr":
            feed_translation(msg, s, text)
        else:
            await msg.reply_text("Video ကို အရင်ပို့ပါ")
        return
    vid = msg.video or (doc if doc and (doc.mime_type or "").startswith("video") else None)
    if not vid:
        await msg.reply_text("Video သို့မဟုတ် .txt ဖိုင်ပဲ လက်ခံပါတယ်")
        return
    try:
        f = await vid.get_file()
        path = os.path.join(BASE, f"upload_{update.effective_chat.id}.mp4")
        await f.download_to_drive(path)
    except Exception as ex:
        await msg.reply_text("❌ ဖိုင်ကြီးလို့ ဆွဲမရပါ (Bot API က 20MB ထိ)။ Link နဲ့ ပို့ပါ၊ "
                             "ဒါမှမဟုတ် Local Bot API ဖွင့်ပါ။\n" + str(ex)[:150])
        return
    await start_job(msg, s, path)


def main():
    b = Application.builder().token(TOKEN).concurrent_updates(True)
    api = os.environ.get("BOT_API_URL")
    if api:
        b = b.base_url(f"{api}/bot").base_file_url(f"{api}/file/bot").local_mode(True)
    app = b.build()
    for name, fn in (("start", start), ("settings", settings_cmd), ("rate", rate_cmd),
                     ("model", model_cmd), ("clear", clear_cmd), ("render", render_cmd)):
        app.add_handler(CommandHandler(name, fn))
    app.add_handler(CallbackQueryHandler(on_cb))
    app.add_handler(MessageHandler(filters.VIDEO | filters.Document.ALL, on_file))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.run_polling()


if __name__ == "__main__":
    main()
