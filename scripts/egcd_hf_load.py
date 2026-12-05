"""Shared Hugging Face model load for EGCD Kaggle / GPU runs."""

from __future__ import annotations

import os
from typing import Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def silence_safetensors_conversion() -> None:
    """Stop Transformers from spawning Thread-auto_conversion.

    BioMistral ships ``pytorch_model.bin``. Recent Transformers then hits the
    Hub conversion bot, which raises ``KeyError: event_id`` on Kaggle even
    though weights already loaded.

    Official switch: ``DISABLE_SAFETENSORS_CONVERSION=1``.
    """
    os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
    try:
        import transformers.modeling_utils as mu
        import transformers.safetensors_conversion as stc

        def _noop(*_a, **_k):
            return None, None, False

        stc.auto_conversion = _noop  # type: ignore[assignment]
        mu.auto_conversion = _noop  # type: ignore[assignment]
    except Exception:
        pass


def load_causal_lm(hf_id: str, device: str, load_8bit: bool) -> Tuple[Any, Any]:
    silence_safetensors_conversion()
    tok = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dt = torch.float16 if device == "cuda" else torch.float32
    kwargs: dict = dict(trust_remote_code=True, dtype=dt)
    if "BioMistral" in hf_id:
        kwargs["use_safetensors"] = False

    if load_8bit and device == "cuda":
        try:
            from transformers import BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "bitsandbytes / BitsAndBytesConfig required for --load-8bit"
            ) from exc
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = "auto"

    def _from_pretrained():
        try:
            return AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)
        except TypeError:
            kwargs.pop("dtype", None)
            kwargs["torch_dtype"] = dt
            return AutoModelForCausalLM.from_pretrained(hf_id, **kwargs)

    model = _from_pretrained()
    if not (load_8bit and device == "cuda"):
        model = model.to(device)
    model.eval()
    return model, tok
