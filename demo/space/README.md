---
title: Deixis Demo
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
---

# Deixis demo

Private demo for the Deixis GUI pointer models. The built React app is served
at the root; one Gradio endpoint at `/gradio` runs the models on ZeroGPU.

Required Space settings:

- Visibility: private. The models are private; the browser never sees a token.
- Hardware: ZeroGPU (any size; the endpoint asks for short per-model
  durations, 30 s for the 0.8B and 55 s for the 4B).
- Secret: `HF_TOKEN` with read access to the model repos.

Environment variables:

- `DEIXIS_08`: model for the "deixis-0.8b" picker entry, as `repo@revision`.
  Default `eschatialabs/deixis-ckpt-a0-feat2@a0-feat2-wise050`.
- `DEIXIS_4`: model for the "deixis-4b" picker entry, as `repo@revision`.
  Default `eschatialabs/deixis-ckpt-a9-feat2@a9-feat2-wise050`.
- `DEIXIS_08_SCREEN`, `DEIXIS_4_SCREEN`: the screen models the Live page
  asks (ids "deixis-0.8b-screen" and "deixis-4b-screen"), as `repo@revision`.
  Defaults as above. The game pages ask `DEIXIS_08` / `DEIXIS_4`, which may
  be games fine-tunes; an id on the same repo and revision shares the model.
- `HF_TOKEN`: read token for the private model repos (secret).
- `FAKE_MODEL=1`: serve recorded answers (fake_answers.json) on CPU, for
  tests. `FAKE_FAIL=1` makes every fake call fail.

Files: `app.py` (server), `deixis_prompt.py` (prompt and parsers, generated
from the eval harness by `sync_harness.py`), `fake_answers.json` (recorded
answers for `FAKE_MODEL=1`), `static/` (the built React app, `demo/dist`
renamed).
