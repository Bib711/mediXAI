import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import type { AxiosError } from "axios";
import { describe, expect, it, vi } from "vitest";
import { formatApiErrorMessage } from "../../api/client";
import { ResetPasswordModal } from "./ResetPasswordModal";
import type { UserData } from "../../api/types";

const sampleDoctor: UserData = {
  user_id: "doc-reset-1",
  name: "Dr. Kavya Iyer",
  email: "kavya.iyer@medixai.local",
  role: "doctor",
  department: "cardiology",
  authorized_departments: ["cardiology"],
  department_confirmed: true,
  is_active: true,
};

describe("ResetPasswordModal", () => {
  it("shows read-only account info, validates policy and confirmation, toggles visibility, generates password, and requires confirmation before saving", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onConfirmReset = vi.fn().mockResolvedValue(undefined);

    render(
      <ResetPasswordModal
        targetUser={sampleDoctor}
        isSubmitting={false}
        onClose={onClose}
        onConfirmReset={onConfirmReset}
      />
    );

    // Read-only account summary
    expect(screen.getByText("Dr. Kavya Iyer")).toBeInTheDocument();
    expect(screen.getByText("kavya.iyer@medixai.local")).toBeInTheDocument();
    expect(screen.getByText("Cardiology")).toBeInTheDocument();
    expect(screen.getByText("Doctor")).toBeInTheDocument();

    const newInput = screen.getByLabelText("New Password") as HTMLInputElement;
    const confirmInput = screen.getByLabelText("Confirm New Password") as HTMLInputElement;
    expect(newInput.type).toBe("password");
    expect(confirmInput.type).toBe("password");

    // Reject weak/short password and mismatch
    await user.type(newInput, "short");
    await user.type(confirmInput, "mismatch");
    await user.click(screen.getByRole("button", { name: /Save Changes/i }));
    expect(
      screen.getByText(/Password must be at least 12 characters long/i)
    ).toBeInTheDocument();
    expect(
      screen.getByText(/New password and confirmation password do not match/i)
    ).toBeInTheDocument();
    expect(onConfirmReset).not.toHaveBeenCalled();

    // Generate secure password populates both fields cleanly and passes policy
    await user.click(screen.getByRole("button", { name: /Generate Secure Password/i }));
    expect(newInput.value.length).toBe(20);
    expect(confirmInput.value).toBe(newInput.value);
    expect(screen.getByText(/Strength: Very strong/i)).toBeInTheDocument();

    // Toggle visibility on both fields without clearing values
    const showButtons = screen.getAllByRole("button", { name: "Show password" });
    await user.click(showButtons[0]);
    expect(newInput.type).toBe("text");
    expect(newInput.value.length).toBe(20);
    await user.click(showButtons[1]);
    expect(confirmInput.type).toBe("text");
    expect(confirmInput.value).toBe(newInput.value);

    const expectedPassword = newInput.value;

    // First Save click triggers confirmation prompt without submitting yet
    await user.click(screen.getByRole("button", { name: /^Save Changes$/i }));
    expect(screen.getByText("Confirm Password Change")).toBeInTheDocument();
    expect(onConfirmReset).not.toHaveBeenCalled();

    // Confirm triggers callback with exact payload
    await user.click(screen.getByRole("button", { name: /Confirm & Save Changes/i }));
    await waitFor(() => {
      expect(onConfirmReset).toHaveBeenCalledWith("doc-reset-1", {
        new_password: expectedPassword,
        confirm_password: expectedPassword,
      });
    });
  });

  it("clears entered passwords immediately when cancelled and handles API failures gracefully", async () => {
    const user = userEvent.setup();
    const onClose = vi.fn();
    const onConfirmReset = vi
      .fn()
      .mockRejectedValueOnce(new Error("Too many password reset attempts."));

    const { rerender } = render(
      <ResetPasswordModal
        targetUser={sampleDoctor}
        isSubmitting={false}
        onClose={onClose}
        onConfirmReset={onConfirmReset}
      />
    );

    const newInput = screen.getByLabelText("New Password") as HTMLInputElement;
    const confirmInput = screen.getByLabelText("Confirm New Password") as HTMLInputElement;
    await user.type(newInput, "amber river compass pine");
    await user.type(confirmInput, "amber river compass pine");
    await user.click(screen.getByRole("button", { name: /^Save Changes$/i }));
    await user.click(screen.getByRole("button", { name: /Confirm & Save Changes/i }));

    expect(
      await screen.findByText("Too many password reset attempts.")
    ).toBeInTheDocument();

    // Cancel clears local state and invokes onClose
    await user.click(screen.getByRole("button", { name: /^Cancel$/i }));
    expect(onClose).toHaveBeenCalledTimes(1);

    // Reopening starts completely empty
    rerender(
      <ResetPasswordModal
        targetUser={null}
        isSubmitting={false}
        onClose={onClose}
        onConfirmReset={onConfirmReset}
      />
    );
    rerender(
      <ResetPasswordModal
        targetUser={sampleDoctor}
        isSubmitting={false}
        onClose={onClose}
        onConfirmReset={onConfirmReset}
      />
    );
    expect((screen.getByLabelText("New Password") as HTMLInputElement).value).toBe("");
    expect((screen.getByLabelText("Confirm New Password") as HTMLInputElement).value).toBe("");
  });

  it("refuses to render for Admin accounts", () => {
    const adminUser: UserData = {
      ...sampleDoctor,
      user_id: "admin-1",
      role: "admin",
      department: "Governance",
    };
    const { container } = render(
      <ResetPasswordModal
        targetUser={adminUser}
        isSubmitting={false}
        onClose={vi.fn()}
        onConfirmReset={vi.fn()}
      />
    );
    expect(container).toBeEmptyDOMElement();
  });

  it("replaces generic Network Error with actionable sanitized messages", () => {
    const netErr = { message: "Network Error" } as AxiosError;
    expect(formatApiErrorMessage(netErr)).toMatch(/Unable to reach the server/i);

    const timeoutErr = { code: "ECONNABORTED", message: "timeout" } as AxiosError;
    expect(formatApiErrorMessage(timeoutErr)).toMatch(/timed out/i);

    const expiredErr = {
      response: { status: 401, data: {} },
      message: "Request failed",
    } as AxiosError;
    expect(formatApiErrorMessage(expiredErr)).toMatch(/session has expired/i);

    const forbiddenErr = {
      response: { status: 403, data: {} },
      message: "Request failed",
    } as AxiosError;
    expect(formatApiErrorMessage(forbiddenErr)).toMatch(/Permission denied/i);

    const dbErr = {
      response: {
        status: 500,
        data: {
          error: {
            code: "database_error",
            message: "Database update failed while saving the new password. Please try again.",
          },
        },
      },
      message: "Request failed",
    } as AxiosError;
    expect(formatApiErrorMessage(dbErr)).toBe(
      "Database update failed while saving the new password. Please try again."
    );

    const opaque500 = {
      response: { status: 500, data: { detail: "psycopg traceback secret" } },
      message: "Request failed",
    } as AxiosError;
    expect(formatApiErrorMessage(opaque500)).not.toMatch(/psycopg|secret/i);
  });
});
