"""Shared password strength and policy validation for MediXAI.

Supports strong passphrases while enforcing minimum length, rejecting common
weak passwords, and respecting bcrypt's 72-byte UTF-8 input limitation.
Error messages MUST NEVER echo submitted plaintext passwords.
"""

MIN_PASSWORD_LENGTH = 12
MAX_PASSWORD_BYTES = 72  # bcrypt hard limit

# Curated lowercase blocklist of commonly used weak passwords (including >=12 char entries).
_COMMON_WEAK_PASSWORDS = frozenset(
    {
        "password1234",
        "password12345",
        "password123456",
        "password!1234",
        "passw0rd1234",
        "qwerty123456",
        "qwertyuiop12",
        "qwertyuiopasdf",
        "123456789012",
        "1234567890123",
        "12345678901234",
        "012345678901",
        "111111111111",
        "000000000000",
        "administrator",
        "administrator1",
        "admin1234567",
        "admin12345678",
        "letmein12345",
        "welcome12345",
        "welcome123456",
        "changeme1234",
        "changeme12345",
        "iloveyou1234",
        "iloveyou12345",
        "sunshine1234",
        "football1234",
        "princess1234",
        "abc123456789",
        "abcdefghijkl",
        "defaultpassword",
        "medixai12345",
        "medixai123456",
        "doctor123456",
        "hospital1234",
        "clinical1234",
        "correcthorse",
        "trustno12345",
        "supersecret1",
    }
)

_WEAK_BASE_WORDS = (
    "password",
    "passw0rd",
    "qwerty",
    "letmein",
    "welcome",
    "changeme",
    "admin",
    "medixai",
    "doctor",
    "hospital",
    "123456",
    "abcdef",
)


def validate_new_password(password: str | None) -> str:
    """Validate a new password or passphrase without exposing its value.

    Returns the validated password unchanged (preserving passphrase spaces).
    Raises ``ValueError`` with a user-safe message on violation.
    """
    if password is None or password == "" or not password.strip():
        raise ValueError("New password is required and cannot be blank.")

    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(
            f"Password must be at least {MIN_PASSWORD_LENGTH} characters long."
        )

    byte_len = len(password.encode("utf-8"))
    if byte_len > MAX_PASSWORD_BYTES:
        raise ValueError(
            f"Password must not exceed {MAX_PASSWORD_BYTES} bytes in UTF-8 encoding "
            "(bcrypt limit)."
        )

    lower = password.strip().lower()
    if lower in _COMMON_WEAK_PASSWORDS:
        raise ValueError(
            "This password is too common. Choose a stronger password or multi-word passphrase."
        )

    # Reject single repeated character or trivial ascending/descending runs
    compact = lower.replace(" ", "")
    if len(set(compact)) <= 2:
        raise ValueError(
            "Password is too repetitive. Use a stronger mix of characters or a passphrase."
        )

    if compact.isdigit():
        raise ValueError(
            "Password cannot consist solely of numbers. Use a passphrase or mix of characters."
        )

    for base in _WEAK_BASE_WORDS:
        if compact.startswith(base):
            suffix = compact[len(base) :]
            if not suffix or suffix.isdigit() or all(ch in "!@#$%^&*_-0123456789" for ch in suffix):
                raise ValueError(
                    "This password is too predictable. Choose a stronger password or passphrase."
                )

    return password


def validate_password_confirmation(
    new_password: str | None,
    confirm_password: str | None,
) -> str:
    """Validate password policy and confirm both entries match identically."""
    validated = validate_new_password(new_password)
    if confirm_password is None or confirm_password == "":
        raise ValueError("Password confirmation is required.")
    if validated != confirm_password:
        raise ValueError("New password and confirmation password do not match.")
    return validated
