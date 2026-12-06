"""
Alif Lela Studios — episode builder.

Turns one episode file (episodes/<series>/<episode>.json) into:
  out/<id>/<id>_English.mp4      9:16 video with English audio
  out/<id>/<id>_Urdu_audio.wav   Urdu audio track for YouTube's language feature

Stages: images (Cloudflare FLUX) -> voices (Edge TTS) -> music -> video (FFmpeg).
Each stage skips files that already exist, so a re-run resumes, and a bad image
can be fixed by deleting just that file and running again.

Usage:
  python pipeline/build.py episodes/valdora/teaser.json
  python pipeline/build.py episodes/valdora/teaser.json --fake   # offline test, no APIs
Env (only for real runs): CF_ACCOUNT_ID, CF_API_TOKEN
"""
import argparse
import asyncio
import base64
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1080, 1920, 30
T = 0.5                    # transition length (seconds)
VOICE_LEAD = 0.6           # voice starts this long after its shot appears
LANGS = ("en", "ur")
ROOT = Path(__file__).resolve().parent.parent
CF_MODEL = os.environ.get("CF_MODEL", "@cf/black-forest-labs/flux-1-schnell")


def log(msg):
    print(msg, flush=True)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        log("FFmpeg failed:\n" + " ".join(map(str, cmd)) + "\n" + r.stderr[-3000:])
        sys.exit(1)
    return r


def duration(path):
    r = run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=nw=1:nk=1", str(path)])
    return float(r.stdout.strip())


# ---------------------------------------------------------------- images
def full_prompt(ep, shot):
    p = shot["prompt"]
    for name, look in ep["characters"].items():
        p = p.replace(f"[{name}]", look)
    return f"{p}, {ep['style']}"


def to_vertical(img):
    """Centre-crop any image to 9:16 and size it to 1080x1920."""
    img = img.convert("RGB")
    w, h = img.size
    target = 9 / 16
    if w / h > target:
        nw = int(h * target)
        img = img.crop(((w - nw) // 2, 0, (w - nw) // 2 + nw, h))
    else:
        nh = int(w / target)
        img = img.crop((0, (h - nh) // 2, w, (h - nh) // 2 + nh))
    return img.resize((W, H), Image.LANCZOS)


def cloudflare_image(prompt, seed):
    import requests
    acc, tok = os.environ.get("CF_ACCOUNT_ID", ""), os.environ.get("CF_API_TOKEN", "")
    if not acc or not tok:
        log("ERROR: Cloudflare keys missing. Add CF_ACCOUNT_ID and CF_API_TOKEN as repository "
            "secrets, or run with Test mode ticked.")
        sys.exit(1)
    url = f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{CF_MODEL}"
    for attempt in range(4):
        r = requests.post(url, headers={"Authorization": f"Bearer {tok}"},
                          json={"prompt": prompt, "steps": 8}, timeout=120)
        if r.ok:
            data = r.json()["result"]["image"]
            from io import BytesIO
            return Image.open(BytesIO(base64.b64decode(data)))
        log(f"  image attempt {attempt + 1} failed: {r.status_code} {r.text[:200]}")
        if 400 <= r.status_code < 500 and r.status_code != 429:
            break  # a bad request will not succeed on retry
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("Cloudflare image generation failed")


def fake_image(shot):
    img = Image.new("RGB", (W, H))
    d = ImageDraw.Draw(img)
    random.seed(shot["n"])
    c1 = [random.randint(20, 90) for _ in range(3)]
    c2 = [random.randint(120, 220) for _ in range(3)]
    for y in range(H):
        t = y / H
        d.line([(0, y), (W, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(c1, c2)))
    for i in range(0, W, 120):
        d.line([(i, 0), (i, H)], fill=(0, 0, 0), width=3)
    d.text((80, 900), f"SHOT {shot['n']}", fill="white", font=font("bold", 120))
    return img


def make_images(ep, work, fake, ep_dir):
    locked = ep_dir / "locked" / ep["id"]
    for shot in ep["shots"]:
        out = work / "images" / f"{shot['n']:02d}.jpg"
        if out.exists():
            continue
        approved = locked / f"{shot['n']:02d}.jpg"
        if approved.exists():  # an approved image is reused, never regenerated
            log(f"image  shot {shot['n']} (locked)")
            out.write_bytes(approved.read_bytes())
            continue
        log(f"image  shot {shot['n']}")
        img = fake_image(shot) if fake else cloudflare_image(full_prompt(ep, shot), 1000 + shot["n"])
        to_vertical(img).save(out, quality=95)


# ---------------------------------------------------------------- fonts / title card
def font(kind, size):
    candidates = {
        "title": [ROOT / "fonts/Cinzel.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
        "bold": [ROOT / "fonts/Cinzel.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf"],
        "body": [ROOT / "fonts/Lora.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"],
    }[kind]
    for c in candidates:
        if Path(c).exists():
            f = ImageFont.truetype(str(c), size)
            try:
                f.set_variation_by_axes([700 if kind != "body" else 400])
            except Exception:
                pass
            return f
    return ImageFont.load_default(size)


def fit(d, text, kind, size, max_w=W * 0.74):
    """Shrink the font until every line fits inside the safe width (zoom crops edges)."""
    f = font(kind, size)
    while size > 20 and max(d.textlength(l, font=f) for l in text.split("\n")) > max_w:
        size -= 4
        f = font(kind, size)
    return f


def centered(d, y, text, f, fill, spacing=10):
    if isinstance(f, tuple):
        f = fit(d, text, *f)
    for line in text.split("\n"):
        w = d.textlength(line, font=f)
        d.text(((W - w) / 2, y), line, font=f, fill=fill)
        y += f.size + spacing
    return y


def make_title_card(ep, src, dst):
    tc = ep["title_card"]
    img = Image.open(src).convert("RGB")
    shade = Image.new("L", (W, H))
    sd = ImageDraw.Draw(shade)
    for y in range(H):  # dark top and bottom, lighter middle
        edge = min(y, H - y) / (H / 2)
        sd.line([(0, y), (W, y)], fill=int(200 - 110 * edge))
    img = Image.composite(Image.new("RGB", (W, H)), img, shade)
    d = ImageDraw.Draw(img)
    gold, cream = (226, 186, 110), (240, 232, 214)
    y = centered(d, 330, tc["kicker"], ("bold", 40), gold)
    y = centered(d, y + 40, tc["title"], ("title", 190), gold)
    d.line([(W * 0.24, y + 25), (W * 0.76, y + 25)], fill=gold, width=3)
    y = centered(d, y + 55, tc["subtitle"], ("bold", 62), cream)
    centered(d, 1330, tc["tagline"], ("body", 46), cream, spacing=16)
    centered(d, 1680, tc["footer"], ("bold", 38), gold)
    img.save(dst, quality=95)


# ---------------------------------------------------------------- voices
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


def fake_voice(text, path, n):
    secs = max(1.0, len(text.split()) * 0.38)
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi",
         "-i", f"sine=f={300 + 40 * n}:d={secs}", "-af", "volume=0.3", str(path)])


async def make_voices(ep, work, fake):
    for shot in ep["shots"]:
        sp = shot.get("speaker")
        if not sp:
            continue
        for lang in LANGS:
            out = work / "voices" / lang / f"{shot['n']:02d}.mp3"
            if out.exists():
                continue
            log(f"voice  {lang} shot {shot['n']} ({sp})")
            text, cast = shot[lang], ep["voices"][sp][lang]
            if fake:
                fake_voice(text, out, shot["n"])
            elif isinstance(cast[0], list):        # crowd: layer several voices
                parts = []
                for i, (v, r, p) in enumerate(cast):
                    part = out.with_name(f"{out.stem}_c{i}.mp3")
                    await tts(text, v, r, p, part)
                    parts.append(part)
                ins, flt = [], []
                for i, part in enumerate(parts):
                    ins += ["-i", str(part)]
                    flt.append(f"[{i}]adelay={i * 70}|{i * 70},volume=0.8[c{i}]")
                flt.append("".join(f"[c{i}]" for i in range(len(parts)))
                           + f"amix=inputs={len(parts)}:normalize=0,"
                             "aecho=0.8:0.7:40|80:0.3|0.2,volume=0.9")
                run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(flt), str(out)])
            else:
                await tts(text, *cast, out)


# ---------------------------------------------------------------- timing / music
def timeline(ep):
    starts, t = [], 0.0
    for s in ep["shots"]:
        starts.append(t)
        t += s["dur"]
    return starts, t


def make_music(ep, work, total):
    out = work / "music.wav"
    if out.exists():
        return out
    starts, _ = timeline(ep)
    hit = next((st for st, s in zip(starts, ep["shots"]) if s.get("title_card")), total - 6)
    flt = (
        f"anoisesrc=color=brown:d={hit}:a=0.5,lowpass=f=160,volume=0.25[n];"
        f"sine=f=55:d={hit},volume=0.18[s1];"
        f"sine=f=82.4:d={hit},volume=0.08[s2];"
        f"[n][s1][s2]amix=inputs=3:normalize=0,"
        f"volume='0.25+0.75*t/{hit}':eval=frame,afade=t=in:d=3[drone];"
        f"sine=f=42:d={total - hit},volume=1.1,afade=t=out:st=0.05:d={total - hit - 0.1}:curve=exp[boom];"
        f"anoisesrc=color=pink:d=0.6:a=0.4,lowpass=f=900,afade=t=out:d=0.6[crack];"
        f"[boom][crack]amix=inputs=2:normalize=0[hit];"
        f"[drone][hit]concat=n=2:v=0:a=1,aformat=channel_layouts=stereo,"
        f"lowpass=f=4000"
    )
    run(["ffmpeg", "-y", "-v", "error", "-filter_complex", flt, "-ar", "48000", str(out)])
    return out


def mix_audio(ep, work, lang, music, total, dst):
    starts, _ = timeline(ep)
    ins, flt, labels = ["-i", str(music)], ["[0]volume=0.55[m]"], ["[m]"]
    k = 1
    for st, shot in zip(starts, ep["shots"]):
        v = work / "voices" / lang / f"{shot['n']:02d}.mp3"
        if not v.exists():
            continue
        dur = duration(v)
        room = shot["dur"] - VOICE_LEAD
        if dur > room:
            log(f"  note: {lang} shot {shot['n']} voice is {dur:.1f}s, shot has {room:.1f}s (runs over)")
        ms = int((st + VOICE_LEAD) * 1000)
        ins += ["-i", str(v)]
        flt.append(f"[{k}]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms},volume=1.6[v{k}]")
        labels.append(f"[v{k}]")
        k += 1
    flt.append("".join(labels) + f"amix=inputs={len(labels)}:normalize=0:duration=first,"
               f"atrim=0:{total},loudnorm=I=-14:TP=-1.5:LRA=11")
    run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(flt),
         "-ar", "48000", "-ac", "2", str(dst)])


# ---------------------------------------------------------------- video
def shot_clip(img, secs, n, dst):
    frames = int(round(secs * FPS))
    big = f"scale={int(W * 1.5)}:{int(H * 1.5)}"
    moves = [  # alternate slow push-in and gentle drifts
        "z='1+0.12*on/{f}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
        "z='1.12':x='(iw-iw/zoom)*on/{f}':y='ih/2-(ih/zoom/2)'",
        "z='1.12-0.1*on/{f}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'",
        "z='1.12':x='(iw-iw/zoom)*(1-on/{f})':y='ih/2-(ih/zoom/2)'",
    ]
    zp = moves[n % len(moves)].format(f=frames)
    run(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", str(img),
         "-vf", f"{big},zoompan={zp}:d={frames}:s={W}x{H}:fps={FPS},format=yuv420p",
         "-frames:v", str(frames), "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", str(dst)])


def make_video(ep, work, total, dst):
    shots, clips = ep["shots"], []
    for i, shot in enumerate(shots):
        img = work / "images" / f"{shot['n']:02d}.jpg"
        if shot.get("title_card"):
            card = work / "images" / f"{shot['n']:02d}_card.jpg"
            make_title_card(ep, img, card)
            img = card
        secs = shot["dur"] + (T if i < len(shots) - 1 else 0)
        clip = work / "clips" / f"{shot['n']:02d}.mp4"
        log(f"clip   shot {shot['n']} ({secs:.1f}s)")
        shot_clip(img, secs, i, clip)
        clips.append(clip)

    ins = []
    for c in clips:
        ins += ["-i", str(c)]
    flt, prev, offset = [], "[0]", 0.0
    for i in range(1, len(clips)):
        offset += shots[i - 1]["dur"]
        kind = "fadeblack" if shots[i].get("title_card") else "zoomin"
        out = f"[x{i}]" if i < len(clips) - 1 else "[vout]"
        flt.append(f"{prev}[{i}]xfade=transition={kind}:duration={T}:offset={offset:.3f}{out}")
        prev = out
    run(["ffmpeg", "-y", "-v", "error", *ins, "-filter_complex", ";".join(flt), "-map", "[vout]",
         "-t", f"{total}", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
         "-pix_fmt", "yuv420p", str(dst)])


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--fake", action="store_true", help="offline test with placeholder images and tones")
    a = ap.parse_args()

    ep = json.loads(Path(a.episode).read_text(encoding="utf-8"))
    work = ROOT / "out" / ep["id"]
    for sub in ("images", "voices/en", "voices/ur", "clips"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    _, total = timeline(ep)
    log(f"Building {ep['title']} — {len(ep['shots'])} shots, {total:.0f}s")

    make_images(ep, work, a.fake, Path(a.episode).resolve().parent)
    asyncio.run(make_voices(ep, work, a.fake))
    music = make_music(ep, work, total)

    silent = work / "video_silent.mp4"
    make_video(ep, work, total, silent)

    en_audio = work / "audio_en.wav"
    mix_audio(ep, work, "en", music, total, en_audio)
    final = work / f"{ep['id']}_English.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(en_audio),
         "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
         "-shortest", "-movflags", "+faststart", str(final)])

    ur_audio = work / f"{ep['id']}_Urdu_audio.wav"
    mix_audio(ep, work, "ur", music, total, ur_audio)

    log(f"\nDone:\n  {final}\n  {ur_audio}")


if __name__ == "__main__":
    main()
