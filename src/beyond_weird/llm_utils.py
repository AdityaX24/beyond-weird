"""Provider-agnostic chat completion wrapper.

Supports OpenAI, Anthropic, Google Gemini, and Ollama. All providers are
called with deterministic decoding (temperature=0) and JSON-constrained
output where the API supports it.
"""
from __future__ import annotations

import os
from typing import Any

PROVIDER_CHOICES = ["anthropic", "openai", "gemini", "ollama"]

# Deterministic decoding across all providers (paper Section 5).
_TEMPERATURE = 0.0


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    provider: str = "openai",
    model: str = "gpt-4o-mini",
    json_output: bool = False,
    max_tokens: int = 4096,
) -> str:
    """Run a chat completion against the requested provider.

    Args:
        system_prompt: System / instruction message.
        user_prompt: User message containing the item.
        provider: One of ``PROVIDER_CHOICES``.
        model: Model identifier as accepted by that provider's API.
        json_output: If ``True``, request JSON-constrained output where the
            provider supports it; otherwise enforce JSON via the system
            prompt.
        max_tokens: Maximum tokens to generate.

    Returns:
        Raw text response from the model (typically a JSON string when
        ``json_output`` is ``True``).
    """
    provider = provider.lower()

    if provider == "openai":
        return _openai(system_prompt, user_prompt, model, json_output, max_tokens)
    if provider == "anthropic":
        return _anthropic(system_prompt, user_prompt, model, json_output, max_tokens)
    if provider == "gemini":
        return _gemini(system_prompt, user_prompt, model, json_output, max_tokens)
    if provider == "ollama":
        return _ollama(system_prompt, user_prompt, model, json_output, max_tokens)
    raise ValueError(
        f"Unsupported provider: {provider!r}. Choose one of {PROVIDER_CHOICES}."
    )


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------
def _openai(system_prompt: str, user_prompt: str, model: str, json_output: bool, max_tokens: int) -> str:
    import openai  # local import to keep optional deps lazy

    client = openai.OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    args: dict[str, Any] = dict(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={"type": "json_object" if json_output else "text"},
    )
    # Reasoning models (o-series, GPT-5*) reject `temperature` and use
    # `max_completion_tokens` instead of `max_tokens`.
    is_reasoning = model.startswith(("o", "gpt-5"))
    if is_reasoning:
        args["max_completion_tokens"] = max(max_tokens, 16000)
    else:
        args["temperature"] = _TEMPERATURE
        args["max_tokens"] = max_tokens
    response = client.chat.completions.create(**args)
    return response.choices[0].message.content or ""


def _anthropic(system_prompt: str, user_prompt: str, model: str, json_output: bool, max_tokens: int) -> str:
    from anthropic import Anthropic

    client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    if not model.startswith("claude"):
        model = "claude-3-5-haiku-20241022"
    system = system_prompt
    if json_output:
        system = (
            system_prompt
            + "\n\nIMPORTANT: Respond with valid JSON only. "
              "Do not include any text before or after the JSON object."
        )
    response = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=_TEMPERATURE,
        system=system,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


def _gemini(system_prompt: str, user_prompt: str, model: str, json_output: bool, max_tokens: int) -> str:
    """Call Gemini via either an API key or a Vertex AI service account.

    Authentication priority:
      1. ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``) -- public Gemini API.
      2. Vertex AI -- requires ``GOOGLE_APPLICATION_CREDENTIALS`` (path to a
         service-account JSON), ``GOOGLE_CLOUD_PROJECT``, and optionally
         ``GOOGLE_CLOUD_LOCATION`` (default ``us-central1``).
    """
    from google import genai

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if api_key:
        client = genai.Client(api_key=api_key)
    else:
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        creds_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
        if not project or not creds_path:
            raise RuntimeError(
                "Gemini provider requires either GEMINI_API_KEY (or "
                "GOOGLE_API_KEY), or Vertex AI credentials "
                "(GOOGLE_APPLICATION_CREDENTIALS pointing to a service-account "
                "JSON file, plus GOOGLE_CLOUD_PROJECT)."
            )
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
        client = genai.Client(vertexai=True, project=project, location=location)

    if not model.startswith("gemini"):
        model = "gemini-2.5-flash-lite"
    config: dict[str, Any] = {
        "temperature": _TEMPERATURE,
        "max_output_tokens": max_tokens,
    }
    if json_output:
        config["response_mime_type"] = "application/json"
    combined = f"{system_prompt}\n\n{user_prompt}"
    response = client.models.generate_content(
        model=model,
        contents=combined,
        config=config,
    )
    return response.text or ""


def _ollama(system_prompt: str, user_prompt: str, model: str, json_output: bool, max_tokens: int) -> str:
    import ollama

    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        format="json" if json_output else None,
        options={"temperature": _TEMPERATURE, "num_predict": max_tokens},
    )
    return response["message"]["content"]
