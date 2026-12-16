"""
Module: src.services.sentiment_service
Description: Implements local 4-bit quantized FinGPT inference using llama.cpp
             with the official FinGPT-MT instruction template.
"""

import logging
from typing import Optional

from src.config import config

try:
    from llama_cpp import Llama  # type: ignore[import-untyped]
except ImportError:
    Llama = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

# Inference and generation constants
DEFAULT_INFERENCE_THREADS = 4
DEFAULT_CONTEXT_WINDOW = 512
MAX_GENERATION_TOKENS = 15
DETERMINISTIC_TEMPERATURE = 0.01

# Canonical sentiment classification labels
LABEL_POSITIVE = "positive"
LABEL_NEGATIVE = "negative"
LABEL_NEUTRAL = "neutral"

# Exact FinGPT-MT prompt template used during LoRA fine-tuning
FINGPT_PROMPT_TEMPLATE = (
    "Instruction: What is the sentiment of this news? "
    "Please choose an answer from {negative/neutral/positive}\n"
    "Input: {headline}\n"
    "Answer: "
)


class LocalFinGPTAnalyzer:
    """
    Handles local financial sentiment classification via 4-bit GGUF weights.

    Why: Executing quantized FinGPT-MT weights directly in host RAM avoids
    remote API latency, recurring inference costs, and rate limits during
    multi-year historical news scoring.
    """

    def __init__(
        self,
        repo_id: Optional[str] = None,
        filename: Optional[str] = None,
        threads: int = DEFAULT_INFERENCE_THREADS,
    ) -> None:
        """Initializes the llama.cpp runtime and loads GGUF weights."""
        if Llama is None:
            raise RuntimeError(
                "The 'llama-cpp-python' package is not installed. It is only "
                "required for local FinGPT headline scoring; see "
                "requirements.txt for installation instructions."
            )
        if threads <= 0:
            raise ValueError("threads must be a strictly positive integer.")

        target_repo = (repo_id or config.fingpt_gguf_repo).strip()
        target_file = (filename or config.fingpt_gguf_file).strip()
        if not target_repo or not target_file:
            raise ValueError(
                "Both GGUF repo_id and filename must be non-empty strings."
            )

        logger.info("Loading FinGPT weights: %s (%s)", target_repo, target_file)
        self._llm = Llama.from_pretrained(
            repo_id=target_repo,
            filename=target_file,
            n_ctx=DEFAULT_CONTEXT_WINDOW,
            n_threads=threads,
            verbose=False,
        )

    @staticmethod
    def _format_prompt(text: str) -> str:
        """
        Constructs the exact instruction template used in FinGPT training.

        Why: FinGPT LoRA adapters were fine-tuned on this prompt structure;
        wrapping inputs in ChatML headers degrades classification accuracy.
        """
        return FINGPT_PROMPT_TEMPLATE.format(headline=text)

    @staticmethod
    def _parse_sentiment_label(raw_response: str) -> str:
        """
        Extracts a canonical sentiment label from raw model text output.

        Why: Centralizes label normalization and safely defaults ambiguous
        or malformed generations to neutral.
        """
        cleaned = raw_response.strip().lower()
        if LABEL_POSITIVE in cleaned:
            return LABEL_POSITIVE
        if LABEL_NEGATIVE in cleaned:
            return LABEL_NEGATIVE
        return LABEL_NEUTRAL

    def analyze_sentiment(self, text: str) -> str:
        """
        Predicts sentiment ('positive', 'negative', 'neutral') for a headline.

        Why: Allowing 15 tokens without early newline stops gives the model
        enough room to emit the full classification label deterministically.
        """
        if not text or not text.strip():
            return LABEL_NEUTRAL

        prompt = self._format_prompt(text.strip())

        try:
            output = self._llm(
                prompt=prompt,
                max_tokens=MAX_GENERATION_TOKENS,
                temperature=DETERMINISTIC_TEMPERATURE,
            )
            raw_text = str(output["choices"][0]["text"])
            return self._parse_sentiment_label(raw_text)
        except Exception as exc:
            logger.warning("FinGPT sentiment prediction failed: %s", exc)
            return LABEL_NEUTRAL