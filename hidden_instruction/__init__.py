"""Hidden-instruction span localizer: tiny on-device gate before LLM/agent handoff."""
from .scanner import Scanner, scan, scan_fields
__version__ = "0.1.0"
__all__ = ["Scanner", "scan", "scan_fields", "__version__"]
