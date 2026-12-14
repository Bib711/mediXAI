import { describe, expect, it } from "vitest";
import openapiSpec from "../../../../contracts/openapi.json";

describe("OpenAPI Contract Compatibility", () => {
  it("exposes all expected MediXAI v1 endpoints in contracts/openapi.json", () => {
    const spec = openapiSpec as {
      paths: Record<string, Record<string, unknown>>;
    };

    const requiredPaths: Array<[string, string]> = [
      ["/api/v1/health", "get"],
      ["/api/v1/auth/login", "post"],
      ["/api/v1/auth/register", "post"],
      ["/api/v1/auth/me", "get"],
      ["/api/v1/admin/reviews", "get"],
      ["/api/v1/admin/reviews/{specialty}/{feedback_id}/verify", "post"],
      ["/api/v1/admin/training-data", "get"],
      ["/api/v1/admin/patients", "get"],
      ["/api/v1/admin/patients/{patient_id}", "put"],
      ["/api/v1/admin/patients/{patient_id}", "delete"],
      ["/api/v1/patients", "get"],
      ["/api/v1/patients", "post"],
      ["/api/v1/patients/{patient_id}", "get"],
      ["/api/v1/patients/{patient_id}", "put"],
      ["/api/v1/specialties", "get"],
      ["/api/v1/specialties/{name}/schema", "get"],
      ["/api/v1/specialties/{name}/metadata", "get"],
      ["/api/v1/specialties/{name}/evaluation/{plot_name}", "get"],
      ["/api/v1/specialties/{name}/documents/profile", "get"],
      ["/api/v1/specialties/{name}/documents/extract", "post"],
      ["/api/v1/specialties/{name}/predict", "post"],
      ["/api/v1/specialties/pulmonology/predict-image", "post"],
      ["/api/v1/assessments", "get"],
      ["/api/v1/assessments/{assessment_id}", "get"],
      ["/api/v1/assessments/{assessment_id}/feedback", "post"],
      ["/api/v1/assessments/{assessment_id}/feedback", "get"],
      ["/api/v1/assessments/{assessment_id}/report", "post"],
    ];

    for (const [route, method] of requiredPaths) {
      expect(spec.paths[route], `Missing path ${route}`).toBeDefined();
      expect(spec.paths[route][method], `Missing ${method.toUpperCase()} on ${route}`).toBeDefined();
    }
  });
});
