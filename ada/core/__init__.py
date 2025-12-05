"""
🧠 Core Module for Ada v3.0
Contains core AI and memory systems with lightweight, lazy imports.
"""

from importlib import import_module

from .config import (
    ADA_SYSTEM_PROMPT,
    ADA_VERSION,
    ADA_PHASE,
    get_system_prompt,
    get_model_config,
    get_paths,
)

__all__ = [
    # Configuration
    "ADA_SYSTEM_PROMPT",
    "ADA_VERSION",
    "ADA_PHASE",

    # Core Systems
    "AdaCore",
    "AdaNet",

    # Memory Systems
    "long_memory",
    "reflection",
    "MemoryManager",
    "SessionMemory",
    "ConversationTurn",

    # Persona System
    "get_current_persona",
    "get_available_personas",
    "set_persona",
    "Persona",

    # Utility functions
    "get_system_prompt",
    "get_model_config",
    "get_paths",
]

_LAZY_ATTRS = {
    "AdaCore": ("neural_core", "AdaCore"),
    "AdaNet": ("neural_core", "AdaNet"),
    "long_memory": ("long_memory", "long_memory"),
    "reflection": ("reflection", None),
    "MemoryManager": ("memory", "MemoryManager"),
    "SessionMemory": ("memory", "SessionMemory"),
    "ConversationTurn": ("memory", "ConversationTurn"),
    "get_current_persona": ("persona", "get_current_persona"),
    "get_available_personas": ("persona", "get_available_personas"),
    "set_persona": ("persona", "set_persona"),
    "Persona": ("persona", "Persona"),
}


def __getattr__(name):
    """Lazily import expensive subsystems on first access."""
    try:
        module_name, attr_name = _LAZY_ATTRS[name]
    except KeyError as exc:
        raise AttributeError(f"module 'core' has no attribute '{name}'") from exc

    module = import_module(f".{module_name}", __name__)
    value = module if attr_name is None else getattr(module, attr_name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(__all__))