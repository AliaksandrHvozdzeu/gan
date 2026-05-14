"""
GAN REST API — FastAPI inference server.

Endpoints:
    GET  /                    chat UI (index.html)
    GET  /health              liveness + readiness
    GET  /info                model metadata
    POST /generate            full generation (JSON response)
    POST /generate/stream     token-by-token SSE stream
    GET  /docs                Swagger UI
"""

import os
import sys
import json
import time
import logging
import asyncio
from contextlib import asynccontextmanager
from typing import AsyncIterator

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import GAN, GANConfig, BPETokenizer, CharTokenizer

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("gan-api")

# ---------------------------------------------------------------------------
# Model state (loaded once at startup)
# ---------------------------------------------------------------------------

class _State:
    model:     GAN | None = None
    tokenizer             = None
    config:    dict       = {}
    device:    str        = "cpu"
    loaded_at: float      = 0.0
    val_loss:  float      = float("nan")
    checkpoint: str       = ""

state = _State()

CHECKPOINT = os.environ.get("CHECKPOINT_PATH", "output/model.pt")

@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    if not os.path.exists(CHECKPOINT):
        log.error("Checkpoint not found: %s — start training first.", CHECKPOINT)
        yield
        return

    log.info("Loading model from %s", CHECKPOINT)
    t0   = time.time()
    ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)

    state.device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg   = GANConfig(**ckpt["config"])
    model = GAN(cfg).to(state.device)

    incompatible = model.load_state_dict(ckpt["model_state"], strict=False)
    if incompatible.unexpected_keys:
        log.warning("Ignored checkpoint keys: %s", incompatible.unexpected_keys)

    model.eval()

    tok_info = ckpt.get("tokenizer")
    if tok_info and tok_info.get("type") == "bpe":
        tok = BPETokenizer(tok_info["encoding"])
        log.info("Tokenizer: BPE (%s, vocab=%d)", tok_info["encoding"], tok.vocab_size)
    else:
        vocab = ckpt["vocab"]
        tok   = CharTokenizer.__new__(CharTokenizer)
        tok.vocab_size = len(vocab["stoi"])
        tok._stoi      = vocab["stoi"]
        tok._itos      = {int(k): v for k, v in vocab["itos"].items()}
        log.info("Tokenizer: char-level (vocab=%d)", tok.vocab_size)

    state.model      = model
    state.tokenizer  = tok
    state.config     = ckpt["config"]
    state.val_loss   = ckpt.get("val_loss", float("nan"))
    state.loaded_at  = time.time()
    state.checkpoint = CHECKPOINT

    log.info(
        "Model ready | params=%s | device=%s | val_loss=%.4f | load_time=%.2fs",
        f"{model.num_parameters():,}", state.device, state.val_loss, time.time() - t0,
    )

    yield

    log.info("Shutting down")
    del state.model
    if state.device == "cuda":
        torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="GAN API", version="1.0.0", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_static = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=_static), name="static")

# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class GenerateRequest(BaseModel):
    prompt:      str   = Field(default="\n")
    max_tokens:  int   = Field(default=200, ge=1,   le=2000)
    temperature: float = Field(default=0.8, gt=0.0, le=2.0)
    top_k:       int   = Field(default=40,  ge=0,   le=500)

    @field_validator("prompt")
    @classmethod
    def not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("prompt must not be empty")
        return v

    model_config = {"json_schema_extra": {"example": {
        "prompt": "public class", "max_tokens": 300, "temperature": 0.8, "top_k": 40,
    }}}


class GenerateResponse(BaseModel):
    prompt:     str
    generated:  str
    full_text:  str
    tokens_out: int
    elapsed_ms: float
    device:     str


class HealthResponse(BaseModel):
    status:  str
    ready:   bool
    device:  str
    message: str = ""


class InfoResponse(BaseModel):
    model_config = {"protected_namespaces": ()}

    model_params: int
    vocab_size:   int
    block_size:   int
    n_layer:      int
    n_head:       int
    n_embed:      int
    device:       str
    val_loss:     float
    checkpoint:   str

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_model():
    if state.model is None:
        raise HTTPException(503, "Model not loaded. Run training first, then restart the API.")
    return state.model, state.tokenizer


def _encode(prompt: str, tokenizer) -> list[int]:
    if isinstance(tokenizer, CharTokenizer):
        bad = [c for c in prompt if c not in tokenizer._stoi]
        if bad:
            raise HTTPException(422, f"Characters not in vocabulary: {list(set(bad))}")
    return tokenizer.encode(prompt)


def _ctx(ids: list[int]) -> torch.Tensor:
    return torch.tensor(ids, dtype=torch.long, device=state.device).unsqueeze(0)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(os.path.join(_static, "index.html"))


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    ready = state.model is not None
    return HealthResponse(
        status  = "ok" if ready else "degraded",
        ready   = ready,
        device  = state.device,
        message = "" if ready else "Model not loaded.",
    )


@app.get("/info", response_model=InfoResponse, tags=["System"])
async def info():
    model, _ = _require_model()
    import datetime
    cfg = state.config
    return InfoResponse(
        model_params = model.num_parameters(),
        vocab_size   = state.tokenizer.vocab_size,
        block_size   = cfg.get("block_size", 0),
        n_layer      = cfg.get("n_layer", 0),
        n_head       = cfg.get("n_head", 0),
        n_embed      = cfg.get("n_embed", 0),
        device       = state.device,
        val_loss     = state.val_loss,
        checkpoint   = state.checkpoint,
    )


@app.post("/generate", response_model=GenerateResponse, tags=["Inference"])
async def generate(req: GenerateRequest, request: Request):
    model, tokenizer = _require_model()
    ids  = _encode(req.prompt, tokenizer)
    top_k = req.top_k or None

    log.info("generate | %s | prompt=%r tokens=%d", request.client.host, req.prompt[:40], req.max_tokens)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(_ctx(ids), req.max_tokens, req.temperature, top_k)
    elapsed = (time.perf_counter() - t0) * 1000

    full_text = tokenizer.decode(out[0].tolist())
    return GenerateResponse(
        prompt     = req.prompt,
        generated  = full_text[len(req.prompt):],
        full_text  = full_text,
        tokens_out = req.max_tokens,
        elapsed_ms = round(elapsed, 2),
        device     = state.device,
    )


@app.post("/generate/stream", tags=["Inference"])
async def generate_stream(req: GenerateRequest, request: Request):
    """Token-by-token Server-Sent Events stream."""
    model, tokenizer = _require_model()
    ids   = _encode(req.prompt, tokenizer)
    top_k = req.top_k or None

    log.info("stream  | %s | prompt=%r tokens=%d", request.client.host, req.prompt[:40], req.max_tokens)

    async def token_generator() -> AsyncIterator[str]:
        ctx = _ctx(ids)
        with torch.no_grad():
            for _ in range(req.max_tokens):
                cond = ctx[:, -model.cfg.block_size:]
                logits, _ = model(cond)
                logits = logits[:, -1, :] / req.temperature

                if top_k:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = float("-inf")

                probs    = torch.nn.functional.softmax(logits, dim=-1)
                next_id  = torch.multinomial(probs, num_samples=1)
                ctx      = torch.cat([ctx, next_id], dim=1)

                # JSON-encode the character so newlines survive SSE framing.
                yield f"data: {json.dumps(tokenizer.decode([next_id.item()]))}\n\n"
                await asyncio.sleep(0)

        yield 'data: "[DONE]"\n\n'

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
