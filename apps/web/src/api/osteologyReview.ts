import { api } from "./client";
import type {
  ApiResponse,
  OsteologyFeedbackData,
  OsteologyFeedbackRequest,
} from "./types";

export async function submitOsteologyFeedback(
  body: OsteologyFeedbackRequest
): Promise<ApiResponse<OsteologyFeedbackData>> {
  const { data } = await api.post<ApiResponse<OsteologyFeedbackData>>(
    "/specialties/osteology/feedback",
    body
  );
  return data;
}

export async function getOsteologyFeedback(
  reviewId: string
): Promise<ApiResponse<OsteologyFeedbackData>> {
  const { data } = await api.get<ApiResponse<OsteologyFeedbackData>>(
    `/specialties/osteology/feedback/${encodeURIComponent(reviewId)}`
  );
  return data;
}
