"""Serve DeepSeek on Modal behind an OpenAI-compatible API (vLLM).

The StoryScope pipeline talks to it through the `deepseek` provider, so story
generation is unchanged apart from the model.

One-time setup:
    pip install modal && modal setup
    modal secret create storyscope-deepseek DEEPSEEK_API_KEY=<any-long-random-string>
    modal run scripts/modal_deepseek.py::download     # cache weights (~700 GB) in a Volume

Deploy (prints the endpoint URL):
    modal deploy scripts/modal_deepseek.py

Then in .env:
    DEEPSEEK_BASE_URL=https://<workspace>--storyscope-deepseek-serve.modal.run/v1
    DEEPSEEK_API_KEY=<the same string as in the Modal secret>

Generate (results go to data/stories_kannada_deepseek):
    python -m storyscope.story_generation.generate_stories \
        --prompts 'data/prompts_train_{language}.json' --language kannada \
        --output-dir data/stories_kannada --deepseek --resume --parallel 8

Smoke test without the pipeline:
    modal run scripts/modal_deepseek.py::smoke_test

Stop paying for GPUs when finished:
    modal app stop storyscope-deepseek

Cost note: 8x H200 is billed per second while a replica is up. The replica scales
to zero after SCALEDOWN_SECONDS idle, and a cold start must load the weights
(several minutes), so the first request after idle is slow.
"""

import json
import subprocess

import modal

MODEL = "deepseek-ai/DeepSeek-V3.2"  # keep in sync with DEEPSEEK_MODEL in generate_stories.py
MODEL_REVISION = None                # pin a commit hash for reproducibility if you like
GPU = "H200:8"                       # FP8 weights ~700 GB; 8x141 GB fits with room for KV cache
MAX_MODEL_LEN = 65536                # story generation uses max_tokens 60000 in config/models.yaml
SCALEDOWN_SECONDS = 15 * 60
PORT = 8000
MINUTES = 60

app = modal.App("storyscope-deepseek")

image = (
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .pip_install("vllm", "huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "HF_HOME": "/models/hf", "VLLM_USE_V1": "1"})
)

weights = modal.Volume.from_name("storyscope-deepseek-weights", create_if_missing=True)
secret = modal.Secret.from_name("storyscope-deepseek")  # provides DEEPSEEK_API_KEY
# Add modal.Secret.from_name("huggingface") here too if the model ever becomes gated.


@app.function(image=image, volumes={"/models": weights}, timeout=6 * 60 * MINUTES)
def download():
    """Fetch the weights into the Volume once, so server cold starts don't re-download."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=MODEL_REVISION)
    weights.commit()
    print(f"Cached {MODEL} in volume storyscope-deepseek-weights")


@app.function(
    image=image,
    gpu=GPU,
    volumes={"/models": weights},
    secrets=[secret],
    scaledown_window=SCALEDOWN_SECONDS,
    max_containers=1,  # never auto-scale to a second 8-GPU replica (that would double the bill)
    timeout=24 * 60 * MINUTES,
)
@modal.concurrent(max_inputs=64)  # parallel story requests share the one replica (vLLM batches them)
@modal.web_server(port=PORT, startup_timeout=45 * MINUTES)
def serve():
    import os

    cmd = [
        "vllm", "serve", MODEL,
        "--host", "0.0.0.0",
        "--port", str(PORT),
        "--tensor-parallel-size", "8",
        "--max-model-len", str(MAX_MODEL_LEN),
        "--trust-remote-code",
        "--api-key", os.environ["DEEPSEEK_API_KEY"],
        "--served-model-name", MODEL,
    ]
    if MODEL_REVISION:
        cmd += ["--revision", MODEL_REVISION]
    print("Launching:", " ".join(c if c != os.environ["DEEPSEEK_API_KEY"] else "***" for c in cmd))
    subprocess.Popen(cmd)


@app.local_entrypoint()
def smoke_test():
    """Send one short request to the deployed server (modal deploy first)."""
    import os
    import urllib.request

    url = serve.get_web_url().rstrip("/") + "/v1/chat/completions"
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        raise SystemExit("export DEEPSEEK_API_KEY=<same value as in the Modal secret> first")
    body = json.dumps({
        "model": MODEL,
        "messages": [{"role": "user", "content": "ಒಂದು ಚಿಕ್ಕ ಕಥೆ ಬರೆಯಿರಿ (ಎರಡು ವಾಕ್ಯ)."}],
        "max_tokens": 200,
    }).encode()
    req = urllib.request.Request(
        url, body, {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    )
    print(f"POST {url} (first call may take several minutes while the GPUs spin up)")
    with urllib.request.urlopen(req, timeout=60 * MINUTES) as r:
        print(json.load(r)["choices"][0]["message"]["content"])
