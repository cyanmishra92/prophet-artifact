#!/usr/bin/env python3
"""
Model configurations for Prophet artifact.

Defines supported MoE models and their specifications.
"""

# Model configurations for the 5 evaluated models (M1-M5)
MODEL_CONFIGS = {
    # M1: Qwen1.5-MoE-A2.7B
    "qwen": {
        "id": "Qwen/Qwen1.5-MoE-A2.7B",
        "name": "Qwen1.5-MoE",
        "experts": 60,
        "top_k": 4,
        "layers": 24,
        "hidden_size": 2048,
        "total_params": "14.3B",
        "active_params": "2.7B"
    },
    # M2: DeepSeek-MoE-16B
    "deepseek": {
        "id": "deepseek-ai/deepseek-moe-16b-base",
        "name": "DeepSeek-16B",
        "experts": 64,  # Routed experts (excluding shared)
        "top_k": 6,
        "layers": 28,
        "hidden_size": 2048,
        "total_params": "16.4B",
        "active_params": "2.8B"
    },
    # M3: GPT-OSS-20B
    "gpt-oss-20b": {
        "id": "openai/gpt-oss-20b",
        "name": "GPT-OSS-20B",
        "experts": 32,
        "top_k": 4,
        "layers": 24,
        "hidden_size": 4096,
        "total_params": "21B",
        "active_params": "3.6B"
    },
    # M4: Qwen3-30B-A3B
    "qwen3": {
        "id": "Qwen/Qwen3-30B-A3B",
        "name": "Qwen3-30B",
        "experts": 128,
        "top_k": 8,
        "layers": 48,
        "hidden_size": 4096,
        "total_params": "30.5B",
        "active_params": "3.3B"
    },
    # M5: Mixtral-8x7B
    "mixtral": {
        "id": "mistralai/Mixtral-8x7B-v0.1",
        "name": "Mixtral-8x7B",
        "experts": 8,
        "top_k": 2,
        "layers": 32,
        "hidden_size": 4096,
        "total_params": "46.7B",
        "active_params": "12.9B"
    }
}

# Supported datasets for trace collection
DATASETS = [
    "wikitext",        # Language modeling
    "natural_questions",  # Open-domain QA
    "squad",           # Reading comprehension
    "gsm8k",           # Mathematical reasoning
    "humaneval",       # Code generation
    "alpaca"           # Instruction following
]


def get_model_config(model_name: str) -> dict:
    """
    Get configuration for a model by name or HuggingFace ID.

    Args:
        model_name: Model short name (e.g., "mixtral") or HuggingFace ID

    Returns:
        Configuration dictionary with experts, top_k, etc.

    Raises:
        ValueError: If model is not supported
    """
    model_name_lower = model_name.lower()

    # Direct lookup
    if model_name_lower in MODEL_CONFIGS:
        return MODEL_CONFIGS[model_name_lower]

    # Search by HuggingFace ID substring
    for key, config in MODEL_CONFIGS.items():
        if key in model_name_lower or config["id"].lower() in model_name_lower:
            return config

    # Fallback heuristics for unknown models
    if "mixtral" in model_name_lower:
        return {"experts": 8, "top_k": 2}
    elif "qwen" in model_name_lower and "30b" in model_name_lower:
        return {"experts": 128, "top_k": 8}
    elif "qwen" in model_name_lower:
        return {"experts": 60, "top_k": 4}
    elif "deepseek" in model_name_lower:
        return {"experts": 64, "top_k": 6}
    elif "switch" in model_name_lower:
        return {"experts": 128, "top_k": 1}

    raise ValueError(f"Unknown model: {model_name}. Supported: {list(MODEL_CONFIGS.keys())}")


def list_models():
    """Print all supported models."""
    print("Supported MoE Models:")
    print("-" * 80)
    for key, config in MODEL_CONFIGS.items():
        print(f"  {key:15} | {config['name']:15} | {config['experts']:3} experts | "
              f"top-{config['top_k']} | {config['total_params']}")
    print("-" * 80)


if __name__ == "__main__":
    list_models()
