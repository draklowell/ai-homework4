"""OpenRouter access through its OpenAI compatible API."""

from decouple import config
from openai import OpenAI

BASE_URL = "https://openrouter.ai/api/v1"


def make_client() -> OpenAI:
    """Create an OpenRouter client.

    The key is read from the OPENROUTER_API_KEY environment variable or from a
    .env file in the working directory.

    Returns:
        Client for OpenRouter.
    """
    return OpenAI(base_url=BASE_URL, api_key=config("OPENROUTER_API_KEY"))
