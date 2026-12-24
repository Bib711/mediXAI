import { useRef, useState, type InputHTMLAttributes } from "react";
import { Eye, EyeOff } from "lucide-react";

export interface PasswordInputProps
  extends Omit<InputHTMLAttributes<HTMLInputElement>, "type"> {
  wrapperClassName?: string;
}

/** Shared accessible password field with Eye / EyeOff visibility toggle. */
export function PasswordInput({
  className = "clinical-input",
  wrapperClassName = "relative",
  ...props
}: PasswordInputProps) {
  const [showPassword, setShowPassword] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <div className={wrapperClassName}>
      <input
        {...props}
        ref={inputRef}
        type={showPassword ? "text" : "password"}
        className={`${className} pr-10`}
      />
      <button
        type="button"
        aria-label={showPassword ? "Hide password" : "Show password"}
        aria-pressed={showPassword}
        onMouseDown={(e) => {
          // Keep cursor focus in the input when toggling via mouse while typing.
          if (document.activeElement === inputRef.current) {
            e.preventDefault();
          }
        }}
        onClick={() => setShowPassword((prev) => !prev)}
        className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-1 text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring transition-colors"
      >
        {showPassword ? (
          <EyeOff size={15} aria-hidden="true" />
        ) : (
          <Eye size={15} aria-hidden="true" />
        )}
      </button>
    </div>
  );
}
