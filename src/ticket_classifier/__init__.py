"""Support-ticket classifier: ML baseline + Claude escalation + human review."""

__version__ = "1.0.0"
LABELS: tuple[str, ...] = ("billing", "technical_issue", "account_access", "general_inquiry")
