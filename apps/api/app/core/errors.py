"""Standard error handling for MediXAI API.

Provides custom exceptions, error envelope format, and exception handlers.
"""
from fastapi import Request
from fastapi.responses import JSONResponse


# --- Custom Exceptions ---

class MediXAIError(Exception):
    """Base exception for all MediXAI errors."""
    def __init__(self, message: str, code: str = "internal_error"):
        self.message = message
        self.code = code
        super().__init__(message)


class SpecialtyNotFoundError(MediXAIError):
    """Raised when a requested specialty is not registered."""
    def __init__(self, specialty: str):
        super().__init__(
            message=f"Specialty '{specialty}' is not registered.",
            code="specialty_not_found",
        )
        self.specialty = specialty


class ModelNotAvailableError(MediXAIError):
    """Raised when a specialty's model is not loaded or available."""
    def __init__(self, specialty: str, reason: str = "Model not loaded"):
        super().__init__(
            message=f"Model for '{specialty}' is not available: {reason}",
            code="model_not_available",
        )


class InputValidationError(MediXAIError):
    """Raised when input validation fails."""
    def __init__(self, message: str, details: list | None = None):
        super().__init__(message=message, code="validation_error")
        self.details = details


class PredictionError(MediXAIError):
    """Raised when prediction inference fails."""
    def __init__(self, message: str):
        super().__init__(message=message, code="prediction_error")


class FeedbackError(MediXAIError):
    """Raised for feedback-related errors."""
    def __init__(self, message: str):
        super().__init__(message=message, code="feedback_error")


class DocumentProcessingError(MediXAIError):
    """Raised when uploaded document validation or processing fails."""
    def __init__(self, message: str, code: str = "document_error"):
        super().__init__(message=message, code=code)


class UnsupportedDocumentTypeError(DocumentProcessingError):
    """Raised when uploaded file type or content signature is not supported."""
    def __init__(self, message: str):
        super().__init__(message=message, code="unsupported_media_type")


class DocumentPayloadTooLargeError(DocumentProcessingError):
    """Raised when an uploaded file exceeds configured size limits."""
    def __init__(self, message: str):
        super().__init__(message=message, code="payload_too_large")


class UnauthorizedError(MediXAIError):
    """Raised when authentication credentials are missing or invalid."""
    def __init__(self, message: str = "Authentication required"):
        super().__init__(message=message, code="unauthorized")


class ForbiddenError(MediXAIError):
    """Raised when authenticated user lacks required portal or role privileges."""
    def __init__(self, message: str = "Insufficient privileges"):
        super().__init__(message=message, code="forbidden")


class ResourceNotFoundError(MediXAIError):
    """Raised when a requested resource cannot be found."""
    def __init__(self, message: str = "Resource not found"):
        super().__init__(message=message, code="not_found")


class ConflictError(MediXAIError):
    """Raised when a request conflicts with existing recorded state."""
    def __init__(self, message: str = "Resource conflict"):
        super().__init__(message=message, code="conflict")


class RateLimitExceededError(MediXAIError):
    """Raised when too many sensitive requests are attempted in a short window."""
    def __init__(
        self,
        message: str = "Too many requests. Please wait before trying again.",
        retry_after_seconds: int = 60,
    ):
        super().__init__(message=message, code="rate_limit_exceeded")
        self.retry_after_seconds = retry_after_seconds


# --- Error Response Helper ---

def error_response(
    status_code: int,
    code: str,
    message: str,
    details: list | None = None,
    request_id: str | None = None,
) -> JSONResponse:
    """Build a standard error envelope response."""
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error": {
                "code": code,
                "message": message,
                "details": details,
            },
            "meta": {"request_id": request_id},
        },
    )


def _get_request_id(request: Request) -> str | None:
    """Extract request_id from request state if available."""
    return getattr(request.state, "request_id", None)


# --- Exception Handlers ---

async def medixai_error_handler(request: Request, exc: MediXAIError) -> JSONResponse:
    """Handle all MediXAI custom exceptions."""
    status_map = {
        "specialty_not_found": 404,
        "model_not_available": 503,
        "validation_error": 422,
        "prediction_error": 500,
        "feedback_error": 400,
        "document_error": 400,
        "unsupported_media_type": 415,
        "payload_too_large": 413,
        "unauthorized": 401,
        "forbidden": 403,
        "not_found": 404,
        "conflict": 409,
        "rate_limit_exceeded": 429,
        "database_error": 500,
    }
    status_code = status_map.get(exc.code, 500)
    details = getattr(exc, "details", None)
    resp = error_response(
        status_code=status_code,
        code=exc.code,
        message=exc.message,
        details=details,
        request_id=_get_request_id(request),
    )
    retry_after = getattr(exc, "retry_after_seconds", None)
    if retry_after is not None:
        resp.headers["Retry-After"] = str(int(retry_after))
    return resp


async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for unhandled exceptions."""
    return error_response(
        status_code=500,
        code="internal_error",
        message="An unexpected error occurred.",
        request_id=_get_request_id(request),
    )
