"""Hugging Face Space entry point (Gradio SDK on free ZeroGPU hardware).

ZeroGPU only accepts apps started through Gradio's own launcher (that is what
reports the @spaces.GPU functions at startup). So we launch a small Gradio info
page and attach the existing FastAPI app under /api:

    https://<space>.hf.space/api/health
    https://<space>.hf.space/api/predict
    https://<space>.hf.space/api/diagnose/report

Inference runs on CPU, so ZeroGPU quota is never consumed.
"""
import os

# On ZeroGPU, `spaces` must be imported before torch initialises CUDA.
import spaces

import gradio as gr
import torch
from starlette.routing import Mount

# Outside @spaces.GPU calls ZeroGPU can report CUDA as available, which would
# make the model loader pick a GPU it cannot use. Keep inference on CPU.
torch.cuda.is_available = lambda: False

from deployment.api import app as api_module  # noqa: E402

API_PREFIX = "/api"


@spaces.GPU(duration=5)
def _zerogpu_probe():
    """Never called: ZeroGPU requires at least one @spaces.GPU function at startup."""
    return True


async def _api(scope, receive, send):
    """Serve the FastAPI app with the /api prefix stripped.

    The API's auth middleware compares request paths such as "/health" against
    its public list, so it must see the paths without the mount prefix.
    """
    if scope["type"] in ("http", "websocket"):
        scope = dict(scope)
        path = scope["path"]
        if path.startswith(API_PREFIX):
            path = path[len(API_PREFIX):] or "/"
        scope["path"] = path
        scope["raw_path"] = path.encode()
        scope["root_path"] = ""
    await api_module.app(scope, receive, send)


with gr.Blocks(title="AgriShield API") as demo:
    gr.Markdown(
        "# AgriShield plant disease API\n"
        "Backend for the AgriShield mobile app. Endpoints live under `/api` "
        "(`/api/health`, `/api/predict`, `/api/diagnose/report`) and need the API key."
    )


if __name__ == "__main__":
    # A mounted sub-app's startup events never run, so load the models here.
    api_module.load_models()

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,
        prevent_thread_lock=True,
    )
    # Put the API ahead of Gradio's own routes.
    demo.app.router.routes.insert(0, Mount(API_PREFIX, app=_api))
    print(f"[agrishield] API mounted at {API_PREFIX}", flush=True)
    demo.block_thread()
