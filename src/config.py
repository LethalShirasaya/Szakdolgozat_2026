"""
Module: src.config
Description: Centralizes environment-backed configuration for local FinGPT
             weights and optional Hugging Face / ThetaData API credentials.
"""

from dataclasses import dataclass
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_FINGPT_GGUF_REPO = "second-state/FinGPT-MT-Llama-3-8B-LoRA-GGUF"
DEFAULT_FINGPT_GGUF_FILE = "FinGPT-MT-Llama-3-8B-LoRA-Q4_K_M.gguf"


def _resolve_hf_token() -> str:
    """
    Resolves the Hugging Face token across standard environment variable names.

    Why: Keeps config.py consistent with src.data.news_data and Hugging Face
    SDK conventions (HF_TOKEN / HUGGINGFACE_HUB_TOKEN).
    """
    return (
        os.getenv("HF_TOKEN")
        or os.getenv("HUGGINGFACE_HUB_TOKEN")
        or ""
    ).strip()


@dataclass(frozen=True)
class AppConfig:
    """
    Immutable runtime configuration for model weights and optional API keys.

    Why: Prevents accidental mutation of model identifiers or credentials
    during Streamlit reruns and batch experiments.
    """

    hf_token: str = _resolve_hf_token()
    thetadata_api_key: str = os.getenv("THETADATA_API_KEY", "").strip()
    fingpt_gguf_repo: str = os.getenv(
        "FINGPT_GGUF_REPO", DEFAULT_FINGPT_GGUF_REPO
    )
    fingpt_gguf_file: str = os.getenv(
        "FINGPT_GGUF_FILE", DEFAULT_FINGPT_GGUF_FILE
    )


config = AppConfig()