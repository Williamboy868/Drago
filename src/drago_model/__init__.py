"""Plain dense baseline model (PyTorch). The looped model is deliberately absent until the Stage 3 gates PASS (RFC-0003 6.3 item 1)."""
from .config import ModelConfig, count_unique_parameters, flops_per_token, load_model_config, parameter_breakdown
from .model import DenseLM, build_model, causal_mask

__all__ = ["ModelConfig", "DenseLM", "build_model", "causal_mask", "count_unique_parameters", "flops_per_token",
           "load_model_config", "parameter_breakdown"]
