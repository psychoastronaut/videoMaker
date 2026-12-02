# Quality validation

`validate <ep>` runs 74 rules over the finished episode and writes `out/validation_report.json` and `out/validation_report.md`. `build <ep>` closes the loop: render, validate, apply the safe automatic fixes, re-render only what changed, validate again (see [USAGE.md](USAGE.md), Build loop).

Every finding has a stable **id**, a severity (`error` makes `--strict` fail, `warn`, `info`), the evidence (beat and time in the final video), a hint and a machine-readable **fix_action** (or `manual`: only a human can fix it, e.g. a retake in the recording). Thresholds live in `validate:` in `config/default.yaml`; override them per episode in its `config.yaml`.

```bash
python -m src.cli --config episodes/<ep>/config.yaml validate <ep> [--strict] [--json] [--only technical,audio,script,edit,visual,content,package] [--vlm]
python -m src.cli --config episodes/<ep>/config.yaml build <ep> [--no-loop] [--max-iterations N] [--dry-run] [--only-safe] [--strict]
```

`--strict` exits 1 when errors remain. `--vlm` also asks the local VLM (qwen2.5vl:3b via Ollama) for burned-in text (skipped when Ollama is not running).

## fix_action

| action | what the build loop does | safe? |
|---|---|---|
| `polish` | runs the polish rules on the plan (transitions, reading time, minimum beat, tail repeats, uncited overlays) | yes |
| `set_transition` (`beat`, `value`) | sets that beat's transition (default `none`) | yes |
| `replace_asset` (`beat`, `avoid`) | swaps the beat's asset for an unused, on-topic one (fullscreen/punch-in beats only) | yes |
| `set_highlights` / `set_field` (`beat`) | drops unlocated highlights / clears a field | yes |
| `music` (`level_lufs`) | lowers `music.level_lufs` in the episode `config.yaml` | yes |
| `retime` | `retime <ep>`: moves the plan onto the current voice timings | yes |
| `regen_cards` / `regen_package` | re-runs the cutouts stage / the package stage | yes |
| `audio` (`preset`, `notch`, `denoise_strength`) | re-runs the voice chain from the original recording, then retime | no: skipped by `--only-safe` |
| `manual: true` | never applied; listed with time and hint in the final summary | - |

Findings of severity `error` get their fix applied; `warn` findings only when the action is polish, set_transition, set_highlights, music, regen_cards or regen_package, or the rule is EDT-005/EDT-006. Subjective swaps (SigLIP score, burned-in text, resolution, `VIS-*`) stay advisory unless they are errors.

The recorded voice (`raw/voiceover.*`) is never modified and no asset file is ever deleted.

## Thresholds (defaults)

```yaml
validate:
  enabled: true
  loop: true
  max_iterations: 3
  strict: false
  expect_fps: 30
  expect_audio_hz: 48000
  duration_tol: 0.15
  av_drift_max: 0.12
  bitrate_kbps:
  - 1500
  - 25000
  size_mb_max: 900
  black_max: 0.5
  freeze_max: 4.0
  flash_frames: 1
  pace_profile:
    default:
      min: 4
      max: 30
    terminal:
      min: 4
      max: 30
  lufs_tol: 2.0
  lra_max: 11.0
  true_peak_max: -1.0
  clip_runs_max: 0
  short_term_span:
  - -6.0
  - 4.0
  silence_max: 2.5
  noise_floor_max_db: -35.0
  hum_prominence_db: 12.0
  radio_band_loss_db: 4.5
  music_vs_voice_max_db: -16.0
  pump_swings_per_min: 8.0
  lead_rms_min_db: -55.0
  wer_warn: 0.12
  wer_error: 0.3
  retake_ngram: 4
  retake_window: 25.0
  pause_mid: 1.0
  pause_end: 2.5
  repeat_window: 12.0
  template_max_share: 0.6
  template_run_max: 4
  template_min_distinct: 3
  callout_words:
  - 2
  - 5
  coverage_tol: 0.05
  frame_samples: 40
  contrast_min: 4.5
  letterbox_frac: 0.06
  upscale_warn: 2.0
  upscale_error: 3.5
  fallback_share_max: 0.15
  dup_hash_dist: 4
  variety_dup_dist: 6
  variety_color_dist: 24
  variety_near_window: 20.0
  variety_min_distinct: 0.6
  siglip_warn: 0.06
  siglip_weakest: 5
  title_max: 60
  chapters_min: 3
  chapter_min_seconds: 10
  thumb_max_bytes: 2000000
  thumb_contrast_min: 110
  thumb_hash_min_dist: 10
  tags_max_chars: 500
```

## 1. Technical (final file)

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| TEC-001 | error | Video resolution equals pipeline.resolution | exact | re-render with the configured resolution (check pipeline.resolution) | manual |
| TEC-002 | warn | Frame rate equals validate.expect_fps | exact | set pipeline.fps and re-render | manual |
| TEC-003 | error | Video codec h264 and pix_fmt yuv420p (plays everywhere) | h264 + yuv420p | re-render with libx264 / pix_fmt yuv420p | manual |
| TEC-004 | error | Audio is AAC at validate.expect_audio_hz (48 kHz) | aac, 48000 | check pipeline.audio_codec / audio_sample_rate and re-render | manual |
| TEC-005 | warn | Audio has 2 channels (stereo) | 2 | re-render; the mix should be stereo | manual |
| TEC-006 | error | Final duration equals the expected one (audio + intro/outro) | duration_tol | run `retime <ep>` (plan vs voice) then render | `retime` |
| TEC-007 | warn | Bitrate and file size are reasonable | bitrate_kbps, size_mb_max | adjust pipeline.crf / audio_bitrate and re-render | manual |
| TEC-008 | warn | MP4 has faststart (moov before mdat) | moov first | re-render (ffmpeg -movflags +faststart) or `ffmpeg -i f.mp4 -c copy -movflags +faststart g.mp4` | manual |
| TEC-009 | error | No black frames in the middle of the video | black_max seconds | the beat shows missing/black media: replace its asset | `replace_asset` |
| TEC-010 | warn | No frozen picture (diagrams exempt) | freeze_max seconds | a clip ended or the asset is still: replace it or shorten the beat | `replace_asset` |
| TEC-011 | error | No 1-frame flash/glitch | flash_frames | an unexpected transition or a broken frame: make the join a cut | `set_transition` |
| TEC-012 | error | Audio/video in sync (no drift) | av_drift_max seconds | re-render; if it persists, check the voice file with `audio <ep>` | `retime` |
| TEC-013 | warn | Cuts per minute inside the style profile | pace_profile | too many cuts: `polish <ep>` merges short beats; too few: add beats/media | `polish` |
| TEC-014 | error | Final video exists and has a video and an audio stream | - | run `render <ep>` | `render` |

## 2. Audio

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| AUD-001 | warn | Integrated loudness near the target | audio.target_lufs +- lufs_tol | `audio <ep>` re-normalises the voice; for the final mix adjust music.level_lufs | `audio` |
| AUD-002 | warn | Loudness range (LRA) not too wide | lra_max | `audio <ep> --preset natural` (compressor) and keep music.level_lufs steady | `audio` |
| AUD-003 | error | True peak below the ceiling | true_peak_max dBTP | lower the level: `audio <ep>` (limiter) or music.level_lufs | `music` |
| AUD-004 | error | No digital clipping (samples at full scale) | clip_runs_max | the source is clipped: re-record, or `audio <ep>` limiter; lower music.level_lufs | `music` |
| AUD-005 | warn | Short-term loudness stays within a band around the target | short_term_span | uneven voice level: `audio <ep>`; loud/quiet music: music.level_lufs | `audio` |
| AUD-006 | warn | No long silence in the middle | silence_max seconds | shorten the pause (`audio <ep>` max_pause) or cover it with a beat | `audio` |
| AUD-007 | warn | Noise floor far below the voice | noise_floor_max_db (rel. p90) | `audio <ep> --preset podcast`; if still noisy, re-record in a quieter room | `audio` |
| AUD-008 | warn | No residual tone (hum/whine) in the quiet frames | hum_prominence_db | `audio <ep>` finds and notches the line; force it with audio.notch: [Hz] | `audio` |
| AUD-009 | warn | Voice keeps its bandwidth (no 'radio' sound) | radio_band_loss_db | use `audio <ep> --preset natural` or gentle: less denoise | `audio` |
| AUD-010 | error | Music well below the voice during speech | music_vs_voice_max_db | lower music.level_lufs (`music <ep>`) and render | `music` |
| AUD-011 | warn | No audible pumping in the music duck | pump_swings_per_min | raise music.hold / release in config, `music <ep>` | `music` |
| AUD-012 | error | Music licence is CC0/public domain/original, or credited | licence | pick `music --source synth|library` or credit the author in the description | `music` |
| AUD-013 | error | Intro/outro cards present and with sound | lead_rms_min_db | `brand render-cards --force` then render | `render` |

## 3. Script vs voice

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| SCR-001 | warn | Word error rate between script and transcript | wer_warn / wer_error (error) | listen to the flagged spans; re-record the lines that differ, then `retime <ep>` | manual |
| SCR-002 | warn | Script lines missing in the voice | run of >= 4 words | record the missing line (or delete it from the script), then `retime <ep>` | manual |
| SCR-003 | warn | Extra spoken text that is not in the script | run of >= 4 words | cut the extra take from the recording, or add it to the script, then `retime <ep>` | manual |
| SCR-004 | error | Repeated phrase / restart (retake left in the recording) | retake_ngram words in retake_window s | cut the first take out of the recording and run `audio <ep>` + `retime <ep>` | manual |
| SCR-005 | warn | Stutter / doubled word | same word twice in a row | cut the repeat in the recording, `audio <ep>`, `retime <ep>` | manual |
| SCR-006 | warn | Pause too long | pause_mid inside a sentence, pause_end after one | shorten with `audio <ep>` (audio.max_pause) or cut it in the recording | `audio` |
| SCR-007 | warn | A number or technical name was spoken differently | script token vs heard | check the pronunciation at that time; re-record that word, then `retime <ep>` | manual |

## 4. Editing (plan)

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| EDT-001 | warn | Diagrams stay on screen long enough to read | polish.read_per_word / read_min | `polish <ep>` stretches the beat or holds the diagram across neighbours | `polish` |
| EDT-002 | warn | Minimum beat length | polish.min_beat (2.2 s; 3 s for text/diagrams) | `polish <ep>` merges or extends short beats | `polish` |
| EDT-003 | error | No sideways transitions (slide/wipe/smooth) | cut/fade/dissolve only | `polish <ep>` or `fix <ep> "no 0:12 usar corte"` | `set_transition` |
| EDT-004 | warn | Cutout/overlay is cited in the narration (has a purpose) | terms in speech | `polish <ep>` drops uncited overlays | `polish` |
| EDT-005 | warn | No asset repeated in the ending (last tail_window s) | polish.tail_window | `polish <ep>` replaces or merges the repeat | `replace_asset` |
| EDT-006 | warn | Same asset/family not repeated within a window | repeat_window seconds | `fix <ep> "troque o clipe em 1:20"` or `polish <ep>` | `replace_asset` |
| EDT-007 | warn | Highlights only with a real location (not over title/caption) | highlight_trusted | `fix <ep> --review --apply` drops unlocated highlights | `polish` |
| EDT-008 | warn | Callouts: 2-5 words, taken from the speech, never a file name | callout_words | edit callout_text in scene_plan.json or `fix <ep> "troque o callout do beat N"` | manual |
| EDT-009 | warn | Template mix is varied (share, run length, distinct templates) | template_max_share / template_run_max / template_min_distinct | `plan <ep>` again or `fix <ep>` on repeated beats | manual |
| EDT-010 | error | Plan covers the audio continuously and sums to its length | coverage_tol | `retime <ep>` after a new take; `plan <ep>` if the plan is stale | `retime` |
| EDT-011 | warn | Declared cutout/badge/lower-third files exist | - | `cutouts <ep>` then `render <ep>` | manual |
| EDT-012 | error | Every beat points to a known asset | - | `index <ep>` or `fix <ep>` to pick another asset | `replace_asset` |
| EDT-013 | warn | Cross-beat visual variety (no near-duplicate looks, enough distinct looks) | variety_dup_dist / variety_near_window / variety_min_distinct | `plan <ep>` again, `fix <ep> "troque a imagem do beat N"`, or `prefetch <ep>` for a wider candidate pool | `replace_asset` |

## 5. Visual (sampled frames, cards)

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| VIS-001 | warn | Text not cut or touching the frame/card border | edge energy + card ring | regenerate the card (`cutouts <ep>`) with a shorter callout, or `fix <ep>` to rewrite it | `regen_cards` |
| VIS-002 | warn | Badge/lower-third contrast (WCAG) | contrast_min 4.5 | change the theme colours or shorten the text; `cutouts <ep>` then render | `regen_cards` |
| VIS-003 | warn | No burned-in captions/watermarks on the used assets | asset scan / caption band / VLM | `fix <ep> --review --apply` (crop or swap), or set_crop on the beat | `replace_asset` |
| VIS-004 | warn | No letterbox / black bars in the picture | letterbox_frac | `letterbox` crop for that asset (assets.letterbox) or swap it | `replace_asset` |
| VIS-005 | warn | Image large enough for its place (not pixelated) | upscale_warn / upscale_error | `upscale <ep>` (AI upscaling) or `fix <ep>` to use a sharper asset | `replace_asset` |
| VIS-006 | warn | Few cutout/stock fallback cards | fallback_share_max | better subjects/stock queries; `fix <ep> --review` | manual |
| VIS-007 | info | No near-identical pictures in different beats close together | dup_hash_dist | swap one of the beats (`fix <ep>`) | `replace_asset` |
| VIS-008 | error | No black/empty frame inside a beat | mean luma | the media is missing or failed: replace the asset | `replace_asset` |

## 6. Content and licences

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| CNT-001 | warn | SigLIP picture/speech score per beat (weakest listed) | siglip_warn | `fix <ep> --review --apply` or `fix <ep> "troque a imagem do beat N"` | `replace_asset` |
| CNT-002 | warn | Asset description year contradicts the speech | years in description vs speech | swap the asset (`fix <ep>`) or fix the sidecar description (`describe <ep>`) | `replace_asset` |
| CNT-003 | warn | Stock picture on topic | siglip_warn + query terms in speech | better `search_queries` on the beat or use a local asset | `replace_asset` |
| CNT-004 | error | Every used asset has a source and a licence | SOURCES.md / sidecar / stock licence | add the asset to raw/SOURCES.md (file | URL | licence | author) or remove it from the plan | manual |
| CNT-005 | error | Credits in the description for licences that require them | CC-BY, SA, ... | `package <ep>` rebuilds the description with the credits | `regen_package` |
| CNT-006 | warn | Clip audio only where wanted and present | clip_audio | set clip_audio off on the beat or pick a clip with sound | manual |
| CNT-007 | info | No byte-identical assets under different names | sha1 | delete the duplicate file (exclude it with `fix`) | manual |
| CNT-008 | warn | Chosen asset scores below the local-VLM quality minimum | vision.min_asset_score | `fix <ep> \"troque a imagem do beat N\"` or pick a better asset; run `vision <ep>` to refresh scores | `replace_asset` |

## 7. Publication pack

| id | sev | what it measures | threshold | how to fix | fix_action |
|---|---|---|---|---|---|
| PKG-001 | error | Publication files exist (youtube_pack.md, description, tags, thumbs) | - | run `package <ep>` | `regen_package` |
| PKG-002 | error | Title length | title_max (60) characters | `package <ep>` (rules choose <= 60) or shorten in out/titles.md | `regen_package` |
| PKG-003 | warn | No screaming caps / clickbait in titles | caps words, '!!', clickbait phrases | `package <ep>` or rewrite the title | `regen_package` |
| PKG-004 | error | Numbers/facts in titles exist in the script (grounding) | number+unit in script | rewrite the title with a number the script says, or `package <ep>` | `regen_package` |
| PKG-005 | error | Chapters: start 0:00, >= 3, >= 10 s each, inside the duration | chapters_min / chapter_min_seconds | `package <ep>` regenerates chapters from the final duration | `regen_package` |
| PKG-006 | warn | Description has credits/licences and links | Credits + http link | `package <ep>`; fill brand links in branding/ | `regen_package` |
| PKG-007 | error | Thumbs are 1280x720 and under 2 MB | thumb_max_bytes | `package <ep>` (re-encodes)  | `regen_package` |
| PKG-008 | warn | Thumbs legible at 170 px (contrast, text size) | thumb_contrast_min, min_font_px_at_170 | `package <ep>` picks bolder layouts; shorten the thumb text | `regen_package` |
| PKG-009 | warn | Thumbs differ from each other | thumb_hash_min_dist (dHash) | `package <ep> --thumbs 3` with different layouts | `regen_package` |
| PKG-010 | warn | No text cut at the thumb border | edge energy + package_report | shorter thumb text; `package <ep>` | `regen_package` |
| PKG-011 | warn | Tags present and within 500 characters | tags_max_chars | `package <ep>` rewrites tags.txt | `regen_package` |

## Vision score rubric

`vision <ep>` (Stage 2c, `src/vision_score.py`) shows every candidate asset (local photos and clips, the stock pool, the stock the plan picked; video = mid-frame) to a LOCAL vision model through Ollama (`vision.model`, default `qwen2.5vl:3b`; no cloud) and caches the answer by content hash in `work/vision_scores.json`. The model returns a description (caption, subjects, setting), six sub-scores (0-100) and flags. The score is:

```
score = sum(weight_k * subscore_k) / sum(weight_k)  -  sum(flag penalties)      clamped to 0-100
```

| sub-score | weight | measures |
|---|---|---|
| sharpness | 0.20 | focus and detail (also measured as Laplacian variance, averaged with the model) |
| exposure | 0.10 | brightness/contrast, no crushed or blown areas (also measured, averaged) |
| composition | 0.15 | framing and balance, landscape crop with room for captions |
| subject_clarity | 0.20 | one readable subject, no clutter |
| relevance | 0.20 | fit with the narration line (only for beats; otherwise its weight is redistributed) |
| production_value | 0.15 | professional look and resolution |

Flags and penalties: `watermark` 25, `clipart` 20, `lowres` 15, `blurry` 15, `text_overlay` 8, `nsfw` 60, `collage` 10. Everything is configurable under `vision:` (docs/CONFIG.md). Without Ollama a deterministic heuristic fills the same fields (resolution, blur, exposure, aspect; no relevance), so the pipeline never depends on the VLM (`vision.enabled: false` switches the whole stage off).

Use: the scores bias planner/stock selection (`vision.selection_weight`), are stamped on each beat (`asset_score`, `asset_flags` in `scene_plan.json`) and feed **CNT-008** (below `vision.min_asset_score`). **EDT-013** flags near-duplicate looks between nearby beats and a monotone edit (few distinct looks), using perceptual hashes.

## What is not covered

- Text clipping inside rendered video frames is a heuristic (border energy, severity `info`); the reliable checks are on the generated cards (badges, lower thirds) and on the thumbnails.
- Cutout motion (that an overlay really moves) is not measured; only that it is cited in the speech and that its files exist.
- Place names and numbers other than years in asset descriptions are not compared with the speech (CNT-002 compares years).
- SigLIP scores are the ones stored by the planner (`match_score`); the validator does not load the model.
- Pronunciation is judged through the transcript only: a word Whisper mishears looks like a mispronunciation (SCR-007).
- The radio-sound check needs `raw/voiceover.orig.*`; the hum/noise checks run on the cleaned voice.
- Tests: `tests/test_validate_*.py` (unit, injected-defect mutation tests, loop with fakes, golden frames, slow end-to-end). CI runs everything except tests marked `heavy`.
