/**
 * Shared password policy, strength scoring, and CSPRNG password generation.
 * Mirrors backend ``apps/api/app/core/password_policy.py``.
 */

export const MIN_PASSWORD_LENGTH = 12;
export const MAX_PASSWORD_BYTES = 72; // bcrypt hard limit

const COMMON_WEAK_PASSWORDS = new Set([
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
]);

const WEAK_BASE_WORDS = [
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
];

export function getUtf8ByteLength(value: string): number {
  return new TextEncoder().encode(value).length;
}

export function validateNewPassword(password: string): string | null {
  if (!password || !password.trim()) {
    return "New password is required and cannot be blank.";
  }
  if (password.length < MIN_PASSWORD_LENGTH) {
    return `Password must be at least ${MIN_PASSWORD_LENGTH} characters long.`;
  }
  if (getUtf8ByteLength(password) > MAX_PASSWORD_BYTES) {
    return `Password must not exceed ${MAX_PASSWORD_BYTES} bytes in UTF-8 encoding (bcrypt limit).`;
  }

  const lower = password.trim().toLowerCase();
  if (COMMON_WEAK_PASSWORDS.has(lower)) {
    return "This password is too common. Choose a stronger password or multi-word passphrase.";
  }

  const compact = lower.replace(/\s+/g, "");
  if (new Set(compact).size <= 2) {
    return "Password is too repetitive. Use a stronger mix of characters or a passphrase.";
  }
  if (/^\d+$/.test(compact)) {
    return "Password cannot consist solely of numbers. Use a passphrase or mix of characters.";
  }

  for (const base of WEAK_BASE_WORDS) {
    if (compact.startsWith(base)) {
      const suffix = compact.slice(base.length);
      if (!suffix || /^[!@#$%^&*_\-0-9]+$/.test(suffix)) {
        return "This password is too predictable. Choose a stronger password or passphrase.";
      }
    }
  }

  return null;
}

export function validateResetPasswordPair(
  newPassword: string,
  confirmPassword: string
): { newPasswordError: string | null; confirmPasswordError: string | null; valid: boolean } {
  const newPasswordError = validateNewPassword(newPassword);
  let confirmPasswordError: string | null = null;
  if (!confirmPassword) {
    confirmPasswordError = "Password confirmation is required.";
  } else if (newPassword !== confirmPassword) {
    confirmPasswordError = "New password and confirmation password do not match.";
  }
  return {
    newPasswordError,
    confirmPasswordError,
    valid: !newPasswordError && !confirmPasswordError,
  };
}

export interface PasswordStrength {
  score: 0 | 1 | 2 | 3 | 4;
  label: "Too weak" | "Weak" | "Fair" | "Strong" | "Very strong";
  barClass: string;
  textClass: string;
  widthPercent: number;
  byteLength: number;
}

export function evaluatePasswordStrength(password: string): PasswordStrength {
  const byteLength = getUtf8ByteLength(password);
  if (!password) {
    return {
      score: 0,
      label: "Too weak",
      barClass: "bg-zinc-600",
      textClass: "text-muted-foreground",
      widthPercent: 0,
      byteLength,
    };
  }

  const policyError = validateNewPassword(password);
  if (policyError) {
    return {
      score: 1,
      label: "Weak",
      barClass: "bg-red-500",
      textClass: "text-red-400",
      widthPercent: 25,
      byteLength,
    };
  }

  const words = password.trim().split(/\s+/).filter(Boolean);
  let variety = 0;
  if (/[a-z]/.test(password)) variety += 1;
  if (/[A-Z]/.test(password)) variety += 1;
  if (/\d/.test(password)) variety += 1;
  if (/[^a-zA-Z0-9\s]/.test(password)) variety += 1;

  // Reward strong passphrases as well as mixed-character passwords
  const isPassphrase = words.length >= 3 && password.length >= 16;
  if (password.length >= 20 && (variety >= 3 || words.length >= 4)) {
    return {
      score: 4,
      label: "Very strong",
      barClass: "bg-emerald-500",
      textClass: "text-emerald-400",
      widthPercent: 100,
      byteLength,
    };
  }
  if (isPassphrase || (password.length >= 16 && variety >= 3) || (password.length >= 12 && variety === 4)) {
    return {
      score: 3,
      label: "Strong",
      barClass: "bg-emerald-500",
      textClass: "text-emerald-400",
      widthPercent: 78,
      byteLength,
    };
  }
  return {
    score: 2,
    label: "Fair",
    barClass: "bg-amber-500",
    textClass: "text-amber-400",
    widthPercent: 52,
    byteLength,
  };
}

function randomIndex(max: number): number {
  const buf = new Uint32Array(1);
  if (typeof globalThis.crypto !== "undefined" && typeof globalThis.crypto.getRandomValues === "function") {
    globalThis.crypto.getRandomValues(buf);
    return buf[0] % max;
  }
  return Math.floor(Math.random() * max);
}

/** Generate a 20-character CSPRNG password satisfying all MediXAI policy rules. */
export function generateSecurePassword(length = 20): string {
  const upper = "ABCDEFGHJKLMNPQRSTUVWXYZ";
  const lower = "abcdefghijkmnopqrstuvwxyz";
  const digits = "23456789";
  const symbols = "!@#$%^&*-_=+";
  const all = upper + lower + digits + symbols;

  const chars = [
    upper[randomIndex(upper.length)],
    lower[randomIndex(lower.length)],
    digits[randomIndex(digits.length)],
    symbols[randomIndex(symbols.length)],
  ];

  while (chars.length < Math.min(Math.max(length, MIN_PASSWORD_LENGTH), MAX_PASSWORD_BYTES)) {
    chars.push(all[randomIndex(all.length)]);
  }

  // Fisher-Yates shuffle
  for (let i = chars.length - 1; i > 0; i -= 1) {
    const j = randomIndex(i + 1);
    const tmp = chars[i];
    chars[i] = chars[j];
    chars[j] = tmp;
  }

  return chars.join("");
}
