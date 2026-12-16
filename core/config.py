"""Settings, read from .env. Copy .env.example to .env and change the values there."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# mock  = no keys, runs anywhere (default)
# azure = Azure OpenAI
# local = any OpenAI-compatible server: Ollama, vLLM, LM Studio
LLM_MODE = os.getenv("LLM_MODE", "mock").lower()

AZURE_OPENAI_KEY = os.getenv("AZURE_OPENAI_KEY", "")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini")
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

LOCAL_BASE_URL = os.getenv("LOCAL_BASE_URL", "http://localhost:11434/v1")   # Ollama default
LOCAL_MODEL = os.getenv("LOCAL_MODEL", "llama3.2")

# Example prices in USD per 1M tokens, for the cost column. Check current pricing before quoting.
PRICE_IN_PER_M = float(os.getenv("PRICE_IN_PER_M", "0.15"))
PRICE_OUT_PER_M = float(os.getenv("PRICE_OUT_PER_M", "0.60"))
USD_TO_INR = float(os.getenv("USD_TO_INR", "85"))

USECASE_DIR = ROOT / "usecases"
ADAPTER_DIR = ROOT / "adapters"
