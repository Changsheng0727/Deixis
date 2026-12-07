# teacher: label records and cache logprobs

`python -m teacher.label` runs a Holo pointer model with vLLM over the records
of `eschatialabs/deixis-data-v1` and writes per-record results to the same
dataset repo under `labels/<tag>/<source>/`. It serves two plan steps: the
teacher cascade (Holo-3.1-4B labels first, phase 2 item 4) and hard-example
scoring (Holo-3.1-0.8B scored over the pool with pass@K, item 5).

The prompt, constrained JSON output ({"x", "y"} on the 0-1000 grid), chat
template, and the point-in-box hit rule come from
`harness/eval_screenspot_pro.py`, so labels match eval semantics. Images go in
at full resolution unless `--max-pixels` is set (same semantics as
HARNESS_MAX_PIXELS, passed as vLLM `mm_processor_kwargs`).

## Run on a GPU

Run from the repository root on a machine with a bf16 GPU (we used Colab A100
and L4) and HF_TOKEN set, so hub downloads and label uploads work. Point
`--dataset` (or `TEACHER_DATASET`) at your own copy of the training data.

Teacher cascade, first pass with Holo-3.1-4B (A100):

```bash
python -m teacher.label --tag holo-3.1-4b --model Hcompany/Holo-3.1-4B --revision 8c88265a5a159bfd1492db9243733dd2e6e04a6e --out labels --batch-size 64
```

Hard-example scoring with the student (pass@4 at temperature 1, L4):

```bash
python -m teacher.label --tag holo-3.1-0.8b-baseline --model Hcompany/Holo-3.1-0.8B --revision 72da4c53b351eb60e10a7022279019633c479292 --samples 4 --temperature 1.0 --out labels --batch-size 64
```

Smoke test on a few records per source (never writes `_DONE`, so a real run
with the same tag still completes the sources):

```bash
python -m teacher.label --tag smoke --limit-per-source 50 --sources os_atlas --no-upload
```

The runner installs the harness vLLM line before the model loads (same pins as
`harness/eval_screenspot_pro.py`, applied by `ensure_runtime_packages("vllm")`):

```bash
pip install "vllm>=0.34" "nvidia-cutlass-dsl[cu13]==4.8.0"
```

## How it works

- Records are grouped by `image_sha`; every request of one screenshot stays
  consecutive and groups are never split across batches, so vLLM prefix
  caching (`enable_prefix_caching=True`) encodes each image once. Batches mix
  screenshots up to `--batch-size` conversations.
- Decoding is constrained to the harness grounding schema. Default is greedy
  (`--samples 1 --temperature 0.0`); `--samples K --temperature T` adds
  `pass_at_k` (any of K hits) and `hit_share` (fraction of K hits) per record
  for always-solved / never-solved / mixed selection.
- A record is a hit when the predicted point falls inside `bbox_xyxy`
  (inclusive edges, harness rule) or, for point-only records, within
  `--point-tolerance` pixels (default 20) of the point; override per source
  with `--point-tolerance-source SOURCE=PX`. `distance_px` is the pixel
  distance to the box (0 inside) or to the point. `hit` and the cached
  logprobs refer to sample 0.
- Drag-only records (no box, no point) are skipped and counted.

## Output

`labels/<tag>/<source>/part-*.parquet`, one row per record: id, source,
image_sha, instruction, lang, action, image_wh, target_kind, bbox_xyxy, point,
pred_grid, pred_px, hit, distance_px, answer_text, answer_token_ids,
topk_token_ids, topk_logprobs (top 64 per generated token of sample 0, for
offline distillation), n_samples, sample_hits, pass_at_k, hit_share, model,
model_revision, max_pixels.

Resume: after each flushed part the tool uploads the part and
`_progress.json` (the labeled record ids). A rerun skips finished sources
(`_DONE` marker) and already-labeled records, locally or from the hub after a
wipe. `--limit-per-source` runs never write `_DONE`.

## Tests

From the repo root, with the lane venv (`uv venv .venv && uv pip install -r teacher/requirements.txt`):

```bash
python -m pytest teacher/tests -q
```

Fakes only: a stub vLLM and a tiny parquet dataset; no model is loaded.
