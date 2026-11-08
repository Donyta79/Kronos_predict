"""
Mirror module for audit logger under webui package
Re-exports all utilities from kronos.services.audit_logger
"""

import sys
import os

# Ensure project root is in sys.path
_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

from kronos.services.audit_logger import (
    AuditLogger,
    ThreadSafeRotatingFileHandler,
    AuditLogFormatter,
    AuditTracer,
    FastAPIAuditMiddleware,
    get_audit_logger,
    classify_and_capture_error,
    sanitize_variable_for_logging,
    parse_audit_log_line,
    read_recent_audit_logs,
)

__all__ = [
    "AuditLogger",
    "ThreadSafeRotatingFileHandler",
    "AuditLogFormatter",
    "AuditTracer",
    "FastAPIAuditMiddleware",
    "get_audit_logger",
    "classify_and_capture_error",
    "sanitize_variable_for_logging",
    "parse_audit_log_line",
    "read_recent_audit_logs",
]

