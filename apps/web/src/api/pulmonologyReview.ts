import { api, REVIEWER_TOKEN_STORAGE_KEY } from "./client";
import type {
  ApiResponse,
  PulmonologyFeedbackData,
  PulmonologyFeedbackRequest,
  ReviewerSession,
} from "./types";

const REVIEWER_USER_STORAGE_KEY = "medixai.reviewer.user";
const REVIEWER_SIGNED_OUT_KEY = "medixai.reviewer.signed_out";

export function getStoredReviewerSession(): ReviewerSession | null {
  try {
    if (typeof window === "undefined") return null;
    const token = window.sessionStorage.getItem(REVIEWER_TOKEN_STORAGE_KEY);
    const rawUser = window.sessionStorage.getItem(REVIEWER_USER_STORAGE_KEY);
    if (!token || !rawUser) return null;
    const parsedUser = JSON.parse(rawUser) as ReviewerSession["user"];
    if (!parsedUser?.user_id) return null;
    return { token, user: parsedUser };
  } catch {
    return null;
  }
}

export function setStoredReviewerSession(session: ReviewerSession): void {
  try {
    if (typeof window === "undefined") return;
    window.sessionStorage.setItem(REVIEWER_TOKEN_STORAGE_KEY, session.token);
    window.sessionStorage.setItem(REVIEWER_USER_STORAGE_KEY, JSON.stringify(session.user));
    window.sessionStorage.removeItem(REVIEWER_SIGNED_OUT_KEY);
  } catch {
    // Ignore storage errors
  }
}

export function clearStoredReviewerSession(markSignedOut = true): void {
  try {
    if (typeof window === "undefined") return;
    window.sessionStorage.removeItem(REVIEWER_TOKEN_STORAGE_KEY);
    window.sessionStorage.removeItem(REVIEWER_USER_STORAGE_KEY);
    if (markSignedOut) {
      window.sessionStorage.setItem(REVIEWER_SIGNED_OUT_KEY, "1");
    } else {
      window.sessionStorage.removeItem(REVIEWER_SIGNED_OUT_KEY);
    }
  } catch {
    // Ignore storage errors
  }
}

export function isReviewerExplicitlySignedOut(): boolean {
  try {
    if (typeof window === "undefined") return false;
    return window.sessionStorage.getItem(REVIEWER_SIGNED_OUT_KEY) === "1";
  } catch {
    return false;
  }
}

export async function createPulmonologyDemoSession(): Promise<ApiResponse<ReviewerSession>> {
  const { data } = await api.post<ApiResponse<ReviewerSession>>(
    "/specialties/pulmonology/demo-session"
  );
  return data;
}

export async function submitPulmonologyFeedback(
  body: PulmonologyFeedbackRequest
): Promise<ApiResponse<PulmonologyFeedbackData>> {
  const { data } = await api.post<ApiResponse<PulmonologyFeedbackData>>(
    "/specialties/pulmonology/feedback",
    body
  );
  return data;
}

export async function getPulmonologyFeedback(
  reviewId: string
): Promise<ApiResponse<PulmonologyFeedbackData>> {
  const { data } = await api.get<ApiResponse<PulmonologyFeedbackData>>(
    `/specialties/pulmonology/feedback/${encodeURIComponent(reviewId)}`
  );
  return data;
}
