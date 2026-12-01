# Changelog

## 0.1.0 (unreleased)

Initial public release.

- Stages 0-6: voice chain, faster-whisper, asset index (SigLIP2 or Ollama), Ollama planner,
  stock fetch with license audit, rembg cut-outs, FFmpeg render with cache and QA gate.
- Global asset assignment, reuse variety (crops, segments, highlights), template mix and callouts.
- Real-ESRGAN upscaling, vidstab stabilization, letterbox detection.
- `terminal` theme (CRT, boot intro/outro, glitch transitions; `psycho_terminal` stays as an alias).
- Brand profiles (`brands/*.yaml`, `brand:` in the config, env `VIDEOMAKER_BRAND`): channel identity out of the code.
- Stage 7 `package`: thumbnails (3 variants), title candidates, chapters/credits description, tags.
- Thumbnails in the brand's art direction (`thumb_style`): starfield/planet/grid scene, rim-lit rembg cut-outs, HUD frame with CRT finish.
- Dashboard shows the brand tag and logo mark; CLI help grouped into panels (Pipeline, Stages, Quality, Episode, Brand).
- Terminal dashboard (`--run`, `--follow`, `--replay`, `--snapshot`), `new` scaffolding, `render --draft`.
