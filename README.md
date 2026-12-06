# Alif Lela Studios — automated Shorts

Builds a 60-second 9:16 episode in GitHub's free cloud: AI images (Cloudflare FLUX),
English and Urdu voices (Edge TTS), music, motion, transitions and title card (FFmpeg).
Output: an English MP4 plus an Urdu audio track for YouTube's language feature.

## One-time setup (about 10 minutes)

1. **Cloudflare (free image AI)**
   - Sign up at dash.cloudflare.com (free plan, no card).
   - Copy your **Account ID** (on the Workers AI page, "Use REST API").
   - Create an API token with the **Workers AI** permission and copy it.
2. **Add them to this repository**
   - Settings → Secrets and variables → Actions → New repository secret.
   - `CF_ACCOUNT_ID` = your account ID. `CF_API_TOKEN` = your token.

## Build an episode

Actions tab → **Build episode** → Run workflow → pick the episode file → Run.
After about 5 minutes, open the finished run and download **review-N** at the bottom:
it holds the English video, the Urdu audio track and every image.

Tick **Test mode** to check the pipeline with placeholder images and no keys.

## Fix one shot

Images are generated fresh on each run. To change one shot, edit its `prompt`
in the episode file and run again.

## Files

- `episodes/<series>/<episode>.json` — script, prompts, English and Urdu lines, voices
- `pipeline/build.py` — the builder
- `.github/workflows/build-episode.yml` — the cloud job
