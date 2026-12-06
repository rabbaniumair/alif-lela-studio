"""
Alif Lela Studios — episode builder (v2).

episodes/<series>/<episode>.json  ->  out/<id>/<id>_English.mp4 + <id>_Urdu_audio.wav

What it does
  * Characters: one reference portrait per character (episodes/<series>/refs/<Name>.png,
    generated once if missing). Every shot that names [Name] sends that portrait to
    FLUX.2 as a reference image, so faces stay the same across shots and episodes.
  * Timing follows the dialogue: a spoken shot lasts as long as its longer line
    (English or Urdu) plus a short breath. Silent shots use their "dur".
  * Shot types: image (default), text (black card), title (title card over an image).
  * Sound: voices, synthesized trailer effects (boom, whoosh, horn, heartbeat, tick)
    and a rising drone. Urdu track shares the same music and effects.
  * Approved images in episodes/<series>/locked/<id>/NN.jpg are reused, never redrawn.

Usage:  python pipeline/build.py episodes/valdora/teaser.json [--fake]
Env:    CF_ACCOUNT_ID, CF_API_TOKEN (not needed with --fake)
"""
import argparse
import asyncio
import base64
import io
import json
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1080, 1920, 30
LEAD, TAIL = 0.2, 0.35          # silence before / after a spoken line
LANGS = ("en", "ur")
ROOT = Path(__file__).resolve().parent.parent
CF_MODEL = os.environ.get("CF_MODEL", "@cf/black-forest-labs/flux-2-klein-4b")
GEN_W, GEN_H = 720, 1280        # generation size (9:16), upscaled to 1080x1920


def log(msg):
    print(msg, flush=True)


def run(cmd):
    r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        log("Command failed:\n" + " ".join(map(str, cmd))[:1500] + "\n" + r.stderr[-3000:])
        sys.exit(1)
    return r


def duration(path):
    return float(run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                      "-of", "default=nw=1:nk=1", path]).stdout.strip())


# ================================================================ fonts / text
def font(kind, size):
    paths = {"title": ["fonts/Cinzel.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
             "body": ["fonts/Lora.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"]}[kind]
    for p in paths:
        p = ROOT / p if not p.startswith("/") else Path(p)
        if p.exists():
            try:
                f = ImageFont.truetype(str(p), size)
                try:
                    f.set_variation_by_axes([700 if kind == "title" else 400])
                except Exception:
                    pass
                return f
            except OSError:
                continue
    return ImageFont.load_default(size)


def fit(d, text, kind, size, max_w=W * 0.80):
    f = font(kind, size)
    while size > 20 and max(d.textlength(l, font=f) for l in text.split("\n")) > max_w:
        size -= 4
        f = font(kind, size)
    return f


def draw_centered(d, y, text, kind, size, fill, spacing=14, max_w=W * 0.80):
    f = fit(d, text, kind, size, max_w)
    for line in text.split("\n"):
        w = d.textlength(line, font=f)
        d.text(((W - w) / 2, y), line, font=f, fill=fill)
        y += f.size + spacing
    return y


def captioned(src, text, dst):
    """Burn a short caption (e.g. 'UPLOAD COMPLETE') into the lower middle of an image."""
    img = Image.open(src).convert("RGBA")
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    f = None
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",):
        if Path(p).exists():
            f = ImageFont.truetype(p, 54)
    f = f or font("title", 54)
    w = d.textlength(text, font=f)
    x, y = (W - w) / 2, H * 0.70
    d.rounded_rectangle([x - 40, y - 26, x + w + 40, y + 54 + 26], radius=26, fill=(0, 0, 0, 170))
    d.text((x, y), text, font=f, fill=(255, 255, 255, 255))
    Image.alpha_composite(img, layer).convert("RGB").save(dst, quality=95)


def text_card(text, dst):
    img = Image.new("RGB", (W, H), (6, 6, 8))
    d = ImageDraw.Draw(img)
    if text:
        lines = text.split("\n")
        f = fit(d, text, "title", 104)
        block = len(lines) * (f.size + 18)
        draw_centered(d, (H - block) / 2, text, "title", 104, (236, 230, 216), spacing=18)
    img.save(dst, quality=95)


def title_card(ep, bg, dst):
    tc = ep["title_card"]
    img = Image.open(bg).convert("RGB") if bg and Path(bg).exists() else Image.new("RGB", (W, H))
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for y in range(H):
        edge = min(y, H - y) / (H / 2)
        sd.line([(0, y), (W, y)], fill=int(215 - 95 * edge))
    img = Image.composite(Image.new("RGB", (W, H)), img, shade)
    d = ImageDraw.Draw(img)
    gold, cream = (226, 186, 110), (240, 232, 214)
    y = draw_centered(d, 700, tc["kicker"], "title", 40, gold)
    y = draw_centered(d, y + 30, tc["title"], "title", 200, gold, max_w=W * 0.78)
    d.line([(W * 0.24, y + 22), (W * 0.76, y + 22)], fill=gold, width=3)
    draw_centered(d, y + 50, tc["subtitle"], "title", 64, cream)
    img.save(dst, quality=95)


# ================================================================ images
NAME = re.compile(r"\[(\w+)\]")
FACE = re.compile(r"@(\w+)")   # @Name: use the portrait only (e.g. a face printed on a banner)


def to_vertical(img):
    img = img.convert("RGB")
    w, h = img.size
    if w / h > 9 / 16:
        nw = int(h * 9 / 16)
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w * 16 / 9)
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return img.resize((W, H), Image.LANCZOS)


def cf_generate(prompt, width, height, refs=()):
    import requests
    acc, tok = os.environ.get("CF_ACCOUNT_ID", ""), os.environ.get("CF_API_TOKEN", "")
    if not acc or not tok:
        log("ERROR: Cloudflare keys missing. Add CF_ACCOUNT_ID and CF_API_TOKEN as repository "
            "secrets, or run with Test mode ticked.")
        sys.exit(1)
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{CF_MODEL}"
    softeners = ["", ", calm composed expression", ", tasteful cinematic still, peaceful mood",
                 ", film poster style, neutral expression", ", soft natural light, documentary style"]
    for attempt in range(len(softeners)):
        files = {"prompt": (None, prompt + softeners[attempt]),
                 "width": (None, str(width)), "height": (None, str(height))}
        for i, ref in enumerate(refs):
            buf = io.BytesIO()
            Image.open(ref).convert("RGB").resize((496, 496)).save(buf, "PNG")
            files[f"input_image_{i}"] = (f"ref{i}.png", buf.getvalue(), "image/png")
        r = requests.post(url, headers={"Authorization": f"Bearer {tok}"}, files=files, timeout=180)
        if r.ok:
            data = r.json()
            img = (data.get("result") or {}).get("image") or data.get("image")
            return Image.open(io.BytesIO(base64.b64decode(img)))
        log(f"  image attempt {attempt + 1} failed: {r.status_code} {r.text[:300]}")
        flagged = "3030" in r.text or "flagged" in r.text
        if 400 <= r.status_code < 500 and r.status_code != 429 and not flagged:
            break
        time.sleep(2 if flagged else 6 * (attempt + 1))
    raise RuntimeError("Cloudflare image generation failed")


def fake_image(label, seed, size=(W, H)):
    img = Image.new("RGB", size)
    d = ImageDraw.Draw(img)
    random.seed(seed)
    c1 = [random.randint(10, 70) for _ in range(3)]
    c2 = [random.randint(90, 200) for _ in range(3)]
    for y in range(size[1]):
        t = y / size[1]
        d.line([(0, y), (size[0], y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
    d.text((40, size[1] // 2), label, fill="white", font=font("title", max(20, size[0] // 12)))
    return img


def make_refs(ep, ep_dir, work, fake):
    """One portrait per character, reused for every shot (and every episode)."""
    refs = {}
    used = {m for s in ep["shots"] for m in NAME.findall(s.get("prompt", "")) + FACE.findall(s.get("prompt", ""))}
    for name in sorted(used):
        locked = ep_dir / "refs" / f"{name}.png"
        out = work / "refs" / f"{name}.png"
        if locked.exists():
            out.write_bytes(locked.read_bytes())
            log(f"ref    {name} (locked)")
        elif not out.exists():
            log(f"ref    {name} (new)")
            look = ep["characters"][name]
            prompt = (f"cinematic head-and-shoulders portrait of {look}, looking slightly off camera, "
                      f"neutral dark grey studio background, soft key light, photorealistic, film grain")
            img = fake_image(name, name, (496, 496)) if fake else cf_generate(prompt, 512, 512)
            img.convert("RGB").resize((496, 496)).save(out)
        refs[name] = out
    return refs


def make_images(ep, ep_dir, work, refs, fake):
    locked_dir = ep_dir / "locked" / ep["id"]
    for shot in ep["shots"]:
        if shot.get("type", "image") != "image":
            continue
        out = work / "images" / f"{shot['n']:02d}.jpg"
        locked = locked_dir / f"{shot['n']:02d}.jpg"
        if out.exists():
            continue
        if locked.exists():
            log(f"image  shot {shot['n']} (locked)")
            out.write_bytes(locked.read_bytes())
            continue
        names = list(dict.fromkeys(NAME.findall(shot["prompt"]) + FACE.findall(shot["prompt"])))[:4]
        prompt = shot["prompt"]
        for i, name in enumerate(names):
            prompt = prompt.replace(f"[{name}]", f"{ep['characters'][name]} "
                                                 f"(exactly the same person and face as in reference image {i})")
            prompt = prompt.replace(f"@{name}", f"the face from reference image {i}")
        prompt = f"{prompt}. {ep['style']}"
        log(f"image  shot {shot['n']}" + (f" with {', '.join(names)}" if names else ""))
        img = fake_image(f"SHOT {shot['n']}", shot["n"]) if fake else \
            cf_generate(prompt, GEN_W, GEN_H, [refs[n] for n in names])
        to_vertical(img).save(out, quality=95)


# ================================================================ voices
async def tts(text, voice, rate, pitch, path):
    import edge_tts
    for attempt in range(4):
        try:
            await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(str(path))
            return
        except Exception as e:
            log(f"  voice attempt {attempt + 1} failed: {e}")
            await asyncio.sleep(3 * (attempt + 1))
    raise RuntimeError(f"TTS failed for {voice}")


async def make_voices(ep, work, fake):
    for shot in ep["shots"]:
        sp = shot.get("speaker")
        if not sp:
            continue
        for lang in LANGS:
            out = work / "voices" / lang / f"{shot['n']:02d}.mp3"
            if out.exists():
                continue
            text, cast = shot[lang], ep["voices"][sp][lang]
            log(f"voice  {lang} shot {shot['n']} ({sp})")
            if fake:
                secs = max(1.0, len(text.split()) * 0.42)
                run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i",
                     f"sine=f={250 + 30 * shot['n']}:d={secs}", "-af", "volume=0.3", out])
            elif isinstance(cast[0], list):            # crowd: several voices layered
                parts = []
                for i, (v, r, p) in enumerate(cast):
                    part = out.with_name(f"{out.stem}_c{i}.mp3")
                    await tts(text, v, r, p, part)
                    parts.append(part)
                ins, flt = [], []
                for i, part in enumerate(parts):
                    ins += ["-i", part]
                    flt.append(f"[{i}]adelay={i * 55}|{i * 55},volume=0.75[c{i}]")
                flt.append("".join(f"[c{i}]" for i in range(len(parts))) +
                           f"amix=inputs={len(parts)}:normalize=0,aecho=0.8:0.75:60|120:0.35|0.25")
                run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(flt), out])
            else:
                await tts(text, *cast, out)


# ================================================================ timing
def plan(ep, work):
    """Work out each shot's length from its dialogue; return start times and total."""
    starts, t = [], 0.0
    for shot in ep["shots"]:
        need = 0.0
        if shot.get("speaker"):
            need = max(duration(work / "voices" / l / f"{shot['n']:02d}.mp3") for l in LANGS) + LEAD + TAIL
        shot["len"] = round(max(shot.get("dur", 0), need, 1.0), 2)
        starts.append(t)
        t += shot["len"]
    return starts, round(t, 2)


# ================================================================ sound effects / music
SFX = {
    "boom": "aevalsrc='0.9*sin(2*PI*42*t)*exp(-1.6*t)+0.5*sin(2*PI*63*t)*exp(-2.4*t)':d=3,"
            "aecho=0.8:0.6:90|180:0.3|0.2,lowpass=f=400",
    "whoosh": "anoisesrc=color=pink:d=0.8:a=0.8,highpass=f=300,lowpass=f=3500,"
              "afade=t=in:d=0.45:curve=exp,afade=t=out:st=0.45:d=0.35",
    "horn": "aevalsrc='0.22*(sgn(sin(2*PI*370*t))+sgn(sin(2*PI*466*t)))':d=0.9,lowpass=f=1800,"
            "afade=t=out:st=0.6:d=0.3",
    "heartbeat": "aevalsrc='0.9*sin(2*PI*52*t)*(exp(-28*mod(t,1.1))+0.7*exp(-28*(mod(t,1.1)-0.27))"
                 "*gte(mod(t,1.1),0.27))':d=2.3,lowpass=f=180",
    "tick": "aevalsrc='0.35*sin(2*PI*1800*t)*exp(-180*mod(t,0.3))':d=1.8",
    "screech": "anoisesrc=color=white:d=1.3:a=0.6,bandpass=f=2600:width_type=h:w=900,"
               "vibrato=f=9:d=0.4,afade=t=in:d=0.08,afade=t=out:st=1.0:d=0.3",
    "impact": "aevalsrc='0.95*sin(2*PI*38*t)*exp(-6*t)':d=1.2[a];"
              "anoisesrc=color=brown:d=0.35:a=0.9,lowpass=f=900,afade=t=out:d=0.35[b];"
              "[a][b]amix=inputs=2:normalize=0",
    "rain": "anoisesrc=color=pink:d=4:a=0.35,highpass=f=500,lowpass=f=7000,"
            "afade=t=in:d=0.4,afade=t=out:st=3.4:d=0.6",
}


def make_sfx(work):
    for name, src in SFX.items():
        out = work / "sfx" / f"{name}.wav"
        if not out.exists():
            if ";" in src:
                run(["ffmpeg", "-y", "-v", "error", "-filter_complex", src, "-ar", "48000", "-ac", "2", out])
            else:
                run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", src, "-ar", "48000", "-ac", "2", out])


def make_music(work, total):
    out = work / "music.wav"
    flt = (f"anoisesrc=color=brown:d={total}:a=0.5,lowpass=f=150,volume=0.22[n];"
           f"sine=f=55:d={total},volume=0.16[a];sine=f=82.4:d={total},volume=0.07[b];"
           f"aevalsrc='0.12*sin(2*PI*48*t)*exp(-9*mod(t,0.75))':d={total}[p];"
           f"[n][a][b][p]amix=inputs=4:normalize=0,volume='0.35+0.65*t/{total}':eval=frame,"
           f"afade=t=in:d=1.5,afade=t=out:st={max(0, total - 1.5)}:d=1.5,aformat=channel_layouts=stereo")
    run(["ffmpeg", "-y", "-v", "error", "-filter_complex", flt, "-ar", "48000", out])
    return out


def mix_audio(ep, work, lang, starts, total, music, dst):
    ins, flt, labels, k = ["-i", music], ["[0]volume=0.5[m]"], ["[m]"], 1
    for st, shot in zip(starts, ep["shots"]):
        cues = []
        v = work / "voices" / lang / f"{shot['n']:02d}.mp3"
        if shot.get("speaker") and v.exists():
            cues.append((v, st + LEAD, 1.7))
        for s in shot.get("sfx", []):
            vol = {"rain": 0.45, "tick": 0.6}.get(s, 0.9)
            cues.append((work / "sfx" / f"{s}.wav", max(0, st - (0.35 if s == "whoosh" else 0)), vol))
        for path, at, vol in cues:
            ms = int(at * 1000)
            ins += ["-i", path]
            flt.append(f"[{k}]aresample=48000,aformat=channel_layouts=stereo,"
                       f"adelay={ms}|{ms},volume={vol}[v{k}]")
            labels.append(f"[v{k}]")
            k += 1
    flt.append("".join(labels) + f"amix=inputs={len(labels)}:normalize=0:duration=first,"
               f"atrim=0:{total},loudnorm=I=-14:TP=-1.5:LRA=9")
    run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(flt),
         "-ar", "48000", "-ac", "2", dst])


# ================================================================ video
def clip(img, secs, idx, dst, flash=False, fade_in=False, still=False):
    frames = max(2, int(round(secs * FPS)))
    amt = 0.025 if still else min(0.14, 0.05 + 0.025 * secs)
    moves = [f"z='1+{amt}*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
             f"z='1+{amt}-{amt}*on/{frames}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
             f"z='1.08':x='(iw-iw/zoom)*on/{frames}':y='ih/2-(ih/zoom/2)'",
             f"z='1+{amt}*on/{frames}':x='iw/2-(iw/zoom/2)':y='(ih-ih/zoom)*0.35'"]
    zp = moves[0] if still else moves[idx % len(moves)]
    vf = f"scale={int(W * 1.5)}:{int(H * 1.5)},zoompan={zp}:d={frames}:s={W}x{H}:fps={FPS}"
    if flash:
        vf += ",fade=t=in:st=0:d=0.18:color=white"
    if fade_in:
        vf += ",fade=t=in:st=0:d=0.35"
    vf += ",format=yuv420p"
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", img, "-vf", vf, "-frames:v", frames,
         "-r", FPS, "-c:v", "libx264", "-preset", "veryfast", "-crf", "16", dst])


def make_video(ep, work, dst):
    lst = work / "clips" / "list.txt"
    lines = []
    for i, shot in enumerate(ep["shots"]):
        kind = shot.get("type", "image")
        c = work / "clips" / f"{shot['n']:02d}.mp4"
        if kind == "text":
            card = work / "images" / f"{shot['n']:02d}_text.jpg"
            text_card(shot.get("text", ""), card)
            clip(card, shot["len"], i, c, fade_in=True, still=True)
        elif kind == "title":
            card = work / "images" / f"{shot['n']:02d}_title.jpg"
            bg = work / "images" / f"{shot.get('bg', 0):02d}.jpg"
            title_card(ep, bg, card)
            clip(card, shot["len"], i, c, fade_in=True, still=True)
        else:
            img = work / "images" / f"{shot['n']:02d}.jpg"
            if shot.get("caption"):
                cap = work / "images" / f"{shot['n']:02d}_caption.jpg"
                captioned(img, shot["caption"], cap)
                img = cap
            clip(img, shot["len"], i, c, flash=shot.get("flash", False), still=bool(shot.get("caption")))
        log(f"clip   shot {shot['n']} {kind} {shot['len']:.1f}s")
        lines.append(f"file '{c.name}'")
    lst.write_text("\n".join(lines))
    run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", dst])


# ================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()

    ep_path = Path(a.episode).resolve()
    ep = json.loads(ep_path.read_text(encoding="utf-8"))
    work = ROOT / "out" / ep["id"]
    for sub in ("refs", "images", "voices/en", "voices/ur", "clips", "sfx"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    log(f"Building {ep['title']} — {len(ep['shots'])} shots")

    refs = make_refs(ep, ep_path.parent, work, a.fake)
    make_images(ep, ep_path.parent, work, refs, a.fake)
    asyncio.run(make_voices(ep, work, a.fake))
    starts, total = plan(ep, work)
    log(f"Length: {total:.1f}s")
    make_sfx(work)
    music = make_music(work, total)

    silent = work / "video_silent.mp4"
    make_video(ep, work, silent)

    en = work / "audio_en.wav"
    mix_audio(ep, work, "en", starts, total, music, en)
    final = work / f"{ep['id']}_English.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-i", silent, "-i", en, "-map", "0:v", "-map", "1:a",
         "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-t", total, "-movflags", "+faststart", final])
    ur = work / f"{ep['id']}_Urdu_audio.wav"
    mix_audio(ep, work, "ur", starts, total, music, ur)

    (work / "timing.json").write_text(json.dumps(
        [{"n": s["n"], "start": st, "len": s["len"]} for st, s in zip(starts, ep["shots"])], indent=1))
    log(f"\nDone ({total:.1f}s):\n  {final}\n  {ur}")


if __name__ == "__main__":
    main()
