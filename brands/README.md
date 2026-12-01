# Brand profiles

A brand profile holds everything that identifies a channel, so the code stays neutral. Select one
with `brand: <name|path>` in an episode config (or `brand: {profile: <name>, ...overrides}`), or with
the environment variable `VIDEOMAKER_BRAND` (wins over the config). Default: `default`.

- `default.yaml` is tracked and neutral. Your own profiles (`brands/<name>.yaml`) are git-ignored.
- Start with `cp brands/default.yaml brands/mychannel.yaml` and edit. Missing fields fall back to
  `default.yaml`; a profile may also `extends: <other profile>`.
- Merge order: `default.yaml` < profile (and its `extends`) < inline overrides in the config.
  Dictionaries merge key by key; lists and scalars are replaced.
- `brands/` holds profiles (YAML you edit); `branding/<profile>/` holds the generated assets: run
  `python -m src.cli brand build` (avatar, logo, banner, social preview, intro/outro cards).
- After changing the brand, re-run `cutouts` and `render --force` (cached frames use the old look).

| Field                                                                      | Meaning                                                                                                                                                                                                 |
| -------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `name`, `handle`, `tagline`                                                | Channel name (planner prompt, description footer, dashboard), `@handle` (thumbnail tag fallback), one-line pitch                                                                                        |
| `links.website`, `links.github`, `links.support`                           | Added to the description; the website host appears on the outro card (`{website}`); empty = omitted                                                                                                     |
| `colors.bg`, `primary`, `secondary`, `accent`, `danger`                    | `[r, g, b]` or `"#rrggbb"`: background, main neon/text, highlight, accent (buttons), errors. Optional fine tuning: `panel`, `grid`, `primary_mid`, `primary_dim`, `rule`, `label` (derived when absent) |
| `fonts.text`, `fonts.display`                                              | TTF paths (project-relative); empty = bundled OFL fonts (Share Tech Mono, VT323)                                                                                                                        |
| `theme`                                                                    | `terminal` (`classic` = blue look; `psycho_terminal` is a legacy alias of `terminal`)                                                                                                                   |
| `logo_text`                                                                | Pixel logo on the intro card (A-Z, 0-9, space; max 12 characters); empty = the name                                                                                                                     |
| `editor_style`                                                             | One line describing the editing style, given to the planner LLM                                                                                                                                         |
| `boot.intro.subtitle`, `boot.intro.status`                                 | Intro card texts                                                                                                                                                                                        |
| `boot.outro.line1`, `line2`, `line3`, `button`                             | Outro card texts (`{website}`, `{name}`, `{handle}` placeholders in `line3`; empty `button` hides the button)                                                                                           |
| `intro_video`, `outro_video` | Optional paths to your own intro/outro videos. They replace the generated boot cards: ffmpeg scales/pads them to the run's resolution and fps once, keeps their audio as the card sound, and the result is cached; the card length is the video's length |
| `sounds.enabled`                                                           | Synthesized boot sounds on/off                                                                                                                                                                          |
| `thumbnail.tag`, `thumbnail.tag_position`                                  | Corner label on thumbnails (empty = handle); `bottom-left` / `bottom-right` / `top-left` / `top-right`                                                                                                  |
| `avatar`                                                                   | Image path shown next to the thumbnail tag                                                                                                                                                              |
| `description.credits_footer`, `description.footer`, `description.hashtags` | Closing text, extra lines and default hashtags of the description                                                                                                                                       |
| `dashboard_title`                                                          | Header of the terminal dashboard                                                                                                                                                                        |
| `manifesto`                                                                | Free text about the channel's proposal (tone, constraints, values); the LLM follows it when writing titles and descriptions                                                                             |
| `title_style`                                                              | `max_chars`, `allow_caps`, `allow_exclamation`, `rules` (list) and `examples` (list of tone examples; never copied). A plain string is also accepted                                                    |
