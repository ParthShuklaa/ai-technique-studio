"""One function to call a language model, whatever the backend.

The app only ever calls chat(). Switching between mock, Azure OpenAI and a local
OpenAI-compatible server (Ollama, vLLM) is a change in .env, not in code.
"""
import time

from core import config


def estimate_tokens(text: str) -> int:
    """About 4 characters per token for English. Good enough for cost estimates."""
    return max(1, len(text) // 4)


def cost_inr(tokens_in: int, tokens_out: int) -> float:
    usd = tokens_in / 1e6 * config.PRICE_IN_PER_M + tokens_out / 1e6 * config.PRICE_OUT_PER_M
    return usd * config.USD_TO_INR


def _client():
    from openai import AzureOpenAI, OpenAI
    if config.LLM_MODE == "azure":
        return AzureOpenAI(api_key=config.AZURE_OPENAI_KEY, azure_endpoint=config.AZURE_OPENAI_ENDPOINT,
                           api_version=config.AZURE_OPENAI_API_VERSION), config.AZURE_OPENAI_DEPLOYMENT
    return OpenAI(base_url=config.LOCAL_BASE_URL, api_key="EMPTY"), config.LOCAL_MODEL


def chat(messages, temperature=0.0, max_tokens=200):
    """Send chat messages to the live model. Returns (text, tokens_in, tokens_out, seconds)."""
    t0 = time.time()
    client, model = _client()
    r = client.chat.completions.create(model=model, messages=messages,
                                       temperature=temperature, max_tokens=max_tokens)
    text = r.choices[0].message.content or ""
    usage = r.usage
    t_in = usage.prompt_tokens if usage else estimate_tokens(str(messages))
    t_out = usage.completion_tokens if usage else estimate_tokens(text)
    return text, t_in, t_out, time.time() - t0


def is_live():
    return config.LLM_MODE in {"azure", "local"}
