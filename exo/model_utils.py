"""Utility functions for working with language models."""
import os
import logging
import dspy
from exo.utils.dspy_utils import OpenRouterLMCallback

logger = logging.getLogger(__name__)


def get_openrouter_key():
    """
    Get the OpenRouter API key from the environment variables.
    """
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("OPENROUTER_API_KEY not found in env")
    return key

def get_openai_key():
    """
    Get the OpenAI API key from the environment variables.
    """
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise ValueError("OPENAI_API_KEY not found in env")
    return key

def get_google_api_key():
    """
    Get the Google API key from the environment variables.
    """
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise ValueError("GEMINI_API_KEY not found in env")
    return key

def get_anthropic_key():
    """
    Get the Anthropic API key from the environment variables.
    """
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise ValueError("ANTHROPIC_API_KEY not found in env")
    return key

def get_gpt_5_mini():
    api_key = get_openai_key()
    lm = dspy.LM(
        # "openai/gpt-5",
        "openai/gpt-5-mini",
        api_key=api_key, 
        max_tokens=32000,
        temperature=1,
    )
    return lm
    
def get_default_lm():
    # grok 4 fast
    api_key = get_openrouter_key()
    lm = dspy.LM(
        "openrouter/x-ai/grok-4-fast",
        api_base="https://openrouter.ai/api/v1",
        api_key=api_key,
        # max_tokens=32000,
        # temperature=1,
        temperature=0.7,
        max_tokens=32_000,
        reasoning={
            'effort': 'medium',
        },
    )
    return lm

def get_deepseek_v3_0324():
    api_key = get_openrouter_key()
    
    lm = dspy.LM(
        "openrouter/deepseek/deepseek-chat-v3-0324",
        api_base="https://openrouter.ai/api/v1",
        api_key=api_key,
        temperature=1.0,
        max_tokens=32_000,
        reasoning={
            'effort': 'medium',
        },
    )
    return lm

def get_gepa_reflection_lm():
    api_key = get_openai_key()
    lm = dspy.LM(
        "openai/gpt-5",
        api_key=api_key, 
        max_tokens=32000,
        temperature=1,
    )
    return lm

MULTIMODAL_LM_MODEL = "gemini/gemini-2.5-flash"
def get_multimodal_lm(model=MULTIMODAL_LM_MODEL):
    return dspy.LM(
        model=model,
        temperature=1,
        max_tokens=32_000,
        api_key=get_google_api_key(),
    )
