import { useEffect, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  KeyRound,
  Loader2,
  Lock,
  RefreshCw,
  ShieldAlert,
  X,
} from "lucide-react";
import { PasswordInput } from "../common/PasswordInput";
import { getSpecialtyMeta } from "../../lib/constants";
import {
  MAX_PASSWORD_BYTES,
  MIN_PASSWORD_LENGTH,
  evaluatePasswordStrength,
  generateSecurePassword,
  validateResetPasswordPair,
} from "../../lib/passwordPolicy";
import type { AdminResetPasswordRequest, UserData } from "../../api/types";

interface ResetPasswordModalProps {
  targetUser: UserData | null;
  isSubmitting: boolean;
  apiError?: string | null;
  onClose: () => void;
  onConfirmReset: (userId: string, payload: AdminResetPasswordRequest) => Promise<void>;
}

export function ResetPasswordModal({
  targetUser,
  isSubmitting,
  apiError,
  onClose,
  onConfirmReset,
}: ResetPasswordModalProps) {
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [submittedOnce, setSubmittedOnce] = useState(false);
  const [showConfirmStep, setShowConfirmStep] = useState(false);
  const [generatedHint, setGeneratedHint] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const resetFormState = () => {
    setNewPassword("");
    setConfirmPassword("");
    setSubmittedOnce(false);
    setShowConfirmStep(false);
    setGeneratedHint(false);
    setLocalError(null);
  };

  useEffect(() => {
    resetFormState();
  }, [targetUser?.user_id]);

  useEffect(() => {
    if (!targetUser) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape" && !isSubmitting) {
        resetFormState();
        onClose();
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [targetUser, isSubmitting]);

  if (!targetUser || (targetUser.role !== "doctor" && targetUser.role !== "assistant")) {
    return null;
  }

  const strength = evaluatePasswordStrength(newPassword);
  const validation = validateResetPasswordPair(newPassword, confirmPassword);
  const deptLabel = targetUser.department
    ? getSpecialtyMeta(targetUser.department).label
    : "Unassigned";
  const roleLabel =
    targetUser.role === "assistant" ? "Department Assistant" : "Doctor";

  const handleClose = () => {
    if (isSubmitting) return;
    resetFormState();
    onClose();
  };

  const handleGenerate = () => {
    const generated = generateSecurePassword(20);
    setNewPassword(generated);
    setConfirmPassword(generated);
    setGeneratedHint(true);
    setLocalError(null);
    setShowConfirmStep(false);
  };

  const handlePrepareConfirm = (e: React.FormEvent) => {
    e.preventDefault();
    setSubmittedOnce(true);
    setLocalError(null);
    if (!validation.valid) {
      return;
    }
    setShowConfirmStep(true);
  };

  const handleFinalSubmit = async () => {
    if (isSubmitting) return;
    setLocalError(null);
    if (!validation.valid) {
      setShowConfirmStep(false);
      setSubmittedOnce(true);
      return;
    }
    try {
      await onConfirmReset(targetUser.user_id, {
        new_password: newPassword,
        confirm_password: confirmPassword,
      });
      resetFormState();
    } catch (err) {
      setShowConfirmStep(false);
      setLocalError(
        err instanceof Error ? err.message : "Failed to reset user password."
      );
    }
  };

  const visibleError = localError || apiError || null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-[2px] p-4"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) {
          handleClose();
        }
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="reset-password-modal-title"
        data-testid="reset-password-modal"
        className="surface-card w-full max-w-lg max-h-[92vh] overflow-y-auto p-5 sm:p-6 space-y-5 shadow-2xl"
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-3 border-b border-border pb-3.5">
          <div className="flex items-start gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-border bg-muted text-foreground">
              <KeyRound size={16} />
            </div>
            <div>
              <h2
                id="reset-password-modal-title"
                className="font-display text-base font-semibold text-foreground"
              >
                Change Password
              </h2>
              <p className="mt-0.5 text-xs text-muted-foreground">
                Set a new password without requiring the current password. Active sessions will be
                invalidated immediately.
              </p>
            </div>
          </div>
          <button
            type="button"
            aria-label="Close password reset modal"
            disabled={isSubmitting}
            onClick={handleClose}
            className="rounded-md p-1.5 text-muted-foreground hover:bg-muted hover:text-foreground transition-colors disabled:opacity-50"
          >
            <X size={16} />
          </button>
        </div>

        {/* Read-only Target Account Summary */}
        <div className="rounded-lg border border-border bg-background p-3.5 grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs">
          <div>
            <span className="block text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
              Full Name
            </span>
            <span className="mt-0.5 block font-semibold text-foreground break-words">
              {targetUser.name}
            </span>
          </div>
          <div>
            <span className="block text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
              Email Address
            </span>
            <span className="mt-0.5 block font-mono text-foreground break-all">
              {targetUser.email}
            </span>
          </div>
          <div>
            <span className="block text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
              Department
            </span>
            <span className="mt-0.5 block text-foreground">{deptLabel}</span>
          </div>
          <div>
            <span className="block text-[10px] font-mono uppercase tracking-wider text-muted-foreground">
              Account Role
            </span>
            <span className="mt-0.5 inline-flex rounded border border-border bg-card px-2 py-0.5 text-[10px] font-mono uppercase text-foreground">
              {roleLabel}
            </span>
          </div>
        </div>

        {visibleError && (
          <div
            role="alert"
            className="flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-950/30 px-3 py-2.5 text-xs text-red-200"
          >
            <AlertTriangle size={14} className="mt-0.5 shrink-0 text-red-400" />
            <span>{visibleError}</span>
          </div>
        )}

        {showConfirmStep ? (
          <div className="space-y-4">
            <div className="rounded-xl border border-amber-500/40 bg-amber-950/25 p-4 space-y-2 text-xs">
              <div className="flex items-center gap-2 font-semibold text-amber-200">
                <ShieldAlert size={15} className="text-amber-400 shrink-0" />
                <span>Confirm Password Change</span>
              </div>
              <p className="text-amber-100/90 leading-relaxed">
                Are you sure you want to save a new password for{" "}
                <span className="font-semibold text-foreground">{targetUser.name}</span> (
                <span className="font-mono">{targetUser.email}</span>)? All existing login
                sessions and JWT tokens for this account will be invalidated immediately, and they
                will need to sign in again.
              </p>
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2">
              <button
                type="button"
                disabled={isSubmitting}
                onClick={() => setShowConfirmStep(false)}
                className="btn-secondary px-3.5 py-2 text-xs"
              >
                Back
              </button>
              <button
                type="button"
                disabled={isSubmitting}
                onClick={handleFinalSubmit}
                className="btn-primary px-4 py-2 text-xs font-semibold"
              >
                {isSubmitting ? (
                  <>
                    <Loader2 size={14} className="animate-spin" />
                    Saving Password...
                  </>
                ) : (
                  <>
                    <Lock size={13} />
                    Confirm &amp; Save Changes
                  </>
                )}
              </button>
            </div>
          </div>
        ) : (
          <form onSubmit={handlePrepareConfirm} noValidate className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs text-muted-foreground">
                Minimum {MIN_PASSWORD_LENGTH} characters (strong passphrases supported).
              </span>
              <button
                type="button"
                onClick={handleGenerate}
                disabled={isSubmitting}
                className="btn-secondary px-2.5 py-1.5 text-[11px] font-medium"
              >
                <RefreshCw size={12} />
                Generate Secure Password
              </button>
            </div>

            {generatedHint && (
              <div
                role="status"
                className="flex items-center gap-2 rounded-lg border border-emerald-500/35 bg-emerald-950/20 px-3 py-2 text-[11px] text-emerald-200"
              >
                <CheckCircle2 size={13} className="shrink-0 text-emerald-400" />
                <span>
                  Generated a 20-character secure password and populated both fields. Use the eye
                  toggle to view and share it securely before saving.
                </span>
              </div>
            )}

            <div className="space-y-1.5">
              <label htmlFor="reset-new-password" className="block text-xs font-medium">
                New Password
              </label>
              <PasswordInput
                id="reset-new-password"
                autoComplete="new-password"
                required
                value={newPassword}
                onChange={(e) => {
                  setNewPassword(e.target.value);
                  setGeneratedHint(false);
                  setLocalError(null);
                }}
                placeholder="Enter a strong password or passphrase"
                className="clinical-input"
              />
              {(submittedOnce || newPassword.length > 0) && validation.newPasswordError && (
                <p role="alert" className="text-[11px] text-red-400">
                  {validation.newPasswordError}
                </p>
              )}

              {/* Strength Indicator */}
              <div className="pt-1 space-y-1">
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-muted">
                  <div
                    className={`h-full transition-all duration-200 ${strength.barClass}`}
                    style={{ width: `${strength.widthPercent}%` }}
                  />
                </div>
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className={strength.textClass}>
                    Strength: {strength.label}
                  </span>
                  <span
                    className={
                      strength.byteLength > MAX_PASSWORD_BYTES
                        ? "text-red-400"
                        : "text-muted-foreground"
                    }
                  >
                    {strength.byteLength} / {MAX_PASSWORD_BYTES} bytes
                  </span>
                </div>
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="reset-confirm-password" className="block text-xs font-medium">
                Confirm New Password
              </label>
              <PasswordInput
                id="reset-confirm-password"
                autoComplete="new-password"
                required
                value={confirmPassword}
                onChange={(e) => {
                  setConfirmPassword(e.target.value);
                  setLocalError(null);
                }}
                placeholder="Re-enter new password"
                className="clinical-input"
              />
              {(submittedOnce || confirmPassword.length > 0) &&
                validation.confirmPasswordError && (
                  <p role="alert" className="text-[11px] text-red-400">
                    {validation.confirmPasswordError}
                  </p>
                )}
            </div>

            <div className="flex flex-wrap items-center justify-end gap-2 pt-2 border-t border-border">
              <button
                type="button"
                disabled={isSubmitting}
                onClick={handleClose}
                className="btn-secondary px-3.5 py-2 text-xs"
              >
                Cancel
              </button>
              <button
                type="submit"
                disabled={isSubmitting}
                className="btn-primary px-4 py-2 text-xs font-semibold"
              >
                <Lock size={13} />
                Save Changes
              </button>
            </div>
          </form>
        )}
      </div>
    </div>
  );
}
