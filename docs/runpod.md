# RunPod: eval image, training image, volume

Two images, one network volume, two mount points. Weights, outputs, and credentials stay on the volume — never baked into an image.

## Images

| Role | Image | Mount | Notes |
| --- | --- | --- | --- |
| **Eval** | `victorama/msm-eval:<tag>-amd64` pinned by digest | volume at `/workspace` | Inspect + vLLM 0.10.2, CUDA 12.8; code at `/app` |
| **Train** | `axolotlai/axolotl-cloud:…` pinned by digest | volume at `/vol` | Axolotl + CUDA 13; do **not** mount at `/workspace` (hides Axolotl’s install) |

Templates (as of the phase-4 calibration session):

| Template | ID | Env highlights |
| --- | --- | --- |
| Eval `msm-eval-baseline` | `wrq072o328` | `HF_HOME=/workspace/hf` `PILOT_DIR=/workspace/pilot-run` `HF_TOKEN` `IMAGE_DIGEST` |
| Train `msm-axolotl-train` | `bdxzr9giuh` | `PILOT_DIR=/vol/pilot-run` `HF_HOME=/vol/hf` `LOG_DIR=/vol/logs` `HF_HUB_OFFLINE=1` `IMAGE_DIGEST` |

Network volume `msm-workspace` (`h35b134ps4`, 100 GB, EUR-IS-1) holds HF cache, merged models, adapters, and `pilot-run/`.

**Folder name.** The experiment ran with the working folder named `pilot-run/` (the templates, the volume, and the eval
image `victorama/msm-eval:20261205b-amd64`, whose `PILOT_DIR` is baked in). The repository now splits it into `data/` (inputs) and `outputs/` (what the runs produced): the code
defaults to those, and the Dockerfile, `run_baseline.sh` and `run_training.sh` default to `/workspace/data` +
`/workspace/outputs` and `/vol/data` + `/vol/outputs`. A new setup should use those paths everywhere below; with the
existing templates and volume, set both `PILOT_DIR` and `OUTPUTS_DIR` to the old folder.

## Eval image pins

| Component | Pin |
| --- | --- |
| Base | `vllm/vllm-openai@sha256:df2607b26bdda2875de4832f4d08da0055b4b6e3570347f3a849bcc652771dd6` (`v0.10.2`) |
| Inspect AI | git `f0f7a7197fe3f71da9e44448b95725ba2ea3db21` |
| Project deps | `requirements-eval.txt` / `.lock` |
| Entrypoint | cleared; `CMD` is `scripts/pod_start.sh` (SSH when `PUBLIC_KEY` is set, then idle) |

Rebuild/push whenever eval-facing code under `msm/common.py`, `scripts/`, or `msm/inspect_tasks/` changes; repoint the template’s image + `IMAGE_DIGEST`.

## Local build (amd64)

```bash
docker build --platform linux/amd64 -t msm-eval:local .
docker run --rm --platform linux/amd64 \
  -e PILOT_DIR=/tmp/data -e HF_HOME=/tmp/hf \
  --entrypoint bash msm-eval:local -elc '
    cd /app
    python3 tests/smoketest.py
    python3 -m unittest tests.test_environment_guards tests.test_inspect_eval
    python3 -m pip check
  '
```

Push a **registry** tag before putting anything in a RunPod template — never `msm-eval:local`.

```bash
export TAG=msm-eval:$(date -u +%Y%m%d)-amd64
docker tag msm-eval:local docker.io/victorama/$TAG
docker push docker.io/victorama/$TAG
docker buildx imagetools inspect docker.io/victorama/$TAG --format '{{.Manifest.Digest}}'
```

## Volume layout

```
/workspace/hf or /vol/hf          # HF cache
…/data/merged/{aft,msm}      # merged base+adapter
…/outputs/adapters/…         # trained LoRAs (shared across pods)
…/outputs/responses/         # eval outputs
…/code/                           # rsynced repo on training pods (/vol/code)
```

rsync to the volume with the pod’s **direct** SSH address (the `ssh.runpod.io` proxy is interactive-only); skip ownership:

```bash
rsync -rt --no-owner --no-group --no-perms -e "ssh -p <port>" data/ root@<ip>:/workspace/data/
```

## Pitfalls we hit

1. **python vs python3** — the vLLM base has only `python3`. Shell scripts must not call bare `python`.
2. **One process per model** — Inspect keeps a vLLM server until process exit; run each model in its own process.
3. **Training mount** — Axolotl lives under `/workspace` in the train image; mounting the volume there hides it. Use `/vol`.
4. **Eval code is baked** — `COPY . /app` at build time; new CLI flags need a new image + template digest.
5. **transformers 5 on Axolotl** — `apply_chat_template(tokenize=True)` defaults to `return_dict=True`; `choose_chat` passes `return_dict=False`.
6. **OCI index digests** — Hub tags may be indexes with attestations; if a pull misbehaves, pin the linux/amd64 manifest digest.
7. **JSONL U+2028** — split on `"\n"`, not `str.splitlines()`, or LINE SEPARATOR rows corrupt training files.
8. **LoRA “max_lora_rank” warnings** — often “adapter already loaded” from concurrent samples; retries succeed; check cream-cheese probes to confirm the adapter applied.
9. **Provenance fingerprints** — renaming scripts that appear in `code_fingerprint` / subset manifests changes those hashes; update or keep the frozen artifact as the record of the code that built it.

## Eval workflow (GPU)

```bash
cd /app
export PILOT_DIR=/workspace/data HF_HOME=/workspace/hf
python3 -m msm.setup.prepare fetch          # if not already on the volume
python3 -m msm.setup.download_weights
bash scripts/run_baseline.sh --smoke    # first hour
bash scripts/run_baseline.sh            # full untouched AFT+MSM
bash scripts/run_baseline.sh --score-only
# Trained adapters:
python3 -m msm.eval.run_eval --condition reversal   # or matched
python3 -m msm.eval.run_eval --adapter-run aft-reversal-N100-s0-lr1e-4 --kinds cheese,direct,neutral
```

## Training workflow (GPU)

```bash
cd /vol/code
export PILOT_DIR=/vol/data HF_HOME=/vol/hf
bash scripts/run_training.sh --check              # pilot equivalence
bash scripts/run_training.sh                      # four pilot adapters
bash scripts/run_training.sh --check-phase4
bash scripts/run_training.sh --calibration 1e-4
```

Generation settings: released chat template, T=0.7, top_p=1, max 80 tokens, both pair orders, five affordability draws. Reports keep RunPod `generation_provenance` separate from the scoring host’s `scoring_runtime`.
