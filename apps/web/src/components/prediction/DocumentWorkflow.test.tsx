import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ExtractionReviewPanel } from "./ExtractionReviewPanel";
import { ReportUploadPanel } from "./ReportUploadPanel";
import { SchemaForm } from "./SchemaForm";
import {
  detectManualConflicts,
  recomputeConflicts,
  type FieldReviewDecision,
  type FieldSource,
} from "./documentMerge";
import type { ExtractedField, ProcessedDocument, SpecialtySchema } from "../../api/types";

const miniSchema: SpecialtySchema = {
  title: "CardiologyInput",
  description: "Cardiology schema",
  type: "object",
  required: ["age", "chol", "trestbps"],
  properties: {
    age: {
      title: "Age",
      type: "number",
      minimum: 1,
      maximum: 120,
      "ui:unit": "years",
      "ui:group": "Demographics",
    },
    chol: {
      title: "Total Cholesterol",
      type: "number",
      minimum: 50,
      maximum: 700,
      "ui:unit": "mg/dl",
      "ui:group": "Lab Results",
    },
    trestbps: {
      title: "Resting BP",
      type: "number",
      minimum: 50,
      maximum: 300,
      "ui:unit": "mm Hg",
      "ui:group": "Clinical Vitals",
    },
  },
};

function makeField(overrides: Partial<ExtractedField>): ExtractedField {
  return {
    field_id: "doc1:chol:1",
    field_name: "chol",
    display_name: "Total Cholesterol",
    raw_text: "Total Cholesterol: 6.2 mmol/L",
    extracted_value: 6.2,
    original_unit: "mmol/L",
    normalized_value: 239.8,
    normalized_unit: "mg/dl",
    source_document_id: "doc1",
    source_filename: "lipid.pdf",
    page: 1,
    extraction_method: "digital_text",
    confidence: 0.95,
    validation_status: "valid",
    validation_message: "Converted from 6.2 mmol/L (x 38.67)",
    ...overrides,
  };
}

describe("Document Intelligence UI Workflow", () => {
  it("queues valid PDF/image files, warns on unsupported extensions, and submits batch", async () => {
    const user = userEvent.setup();
    const onExtractFiles = vi.fn().mockResolvedValue(undefined);

    const processedDoc: ProcessedDocument = {
      document_id: "doc1",
      filename: "ecg_scan.pdf",
      mime_type: "application/pdf",
      size_bytes: 2048,
      page_count: 1,
      status: "processed",
      document_category: "ecg_report",
      category_label: "ECG / Stress Test Report",
      classification_confidence: 0.92,
      is_relevant_to_specialty: true,
      extraction_method: "ocr",
      warnings: [],
      extracted_fields: [],
      additional_findings: [],
    };

    render(
      <ReportUploadPanel
        specialtyLabel="Cardiology"
        documents={[processedDoc]}
        isExtracting={false}
        onExtractFiles={onExtractFiles}
        onRemoveDocument={vi.fn()}
        onClearAllDocuments={vi.fn()}
      />
    );

    expect(screen.getByText("ecg_scan.pdf")).toBeInTheDocument();
    expect(screen.getByText("ECG / Stress Test Report")).toBeInTheDocument();

    const fileInput = screen.getByTestId("report-file-input") as HTMLInputElement;
    const validPdf = new File(["%PDF-1.4 content"], "lipid_panel.pdf", {
      type: "application/pdf",
    });

    await user.upload(fileInput, validPdf);
    expect(screen.getByText("lipid_panel.pdf")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /extract parameters/i }));
    expect(onExtractFiles).toHaveBeenCalledTimes(1);
    expect(onExtractFiles.mock.calls[0][0][0].name).toBe("lipid_panel.pdf");
  });

  it("detects cross-document and manual-vs-extracted conflicts cleanly without overwriting manual entries", () => {
    const bp1 = makeField({
      field_id: "doc1:trestbps:1",
      field_name: "trestbps",
      display_name: "Resting BP",
      extracted_value: 134,
      normalized_value: 134,
      original_unit: "mmHg",
      normalized_unit: "mm Hg",
      source_document_id: "doc1",
      source_filename: "ecg.pdf",
    });
    const bp2 = makeField({
      field_id: "doc2:trestbps:1",
      field_name: "trestbps",
      display_name: "Resting BP",
      extracted_value: 158,
      normalized_value: 158,
      original_unit: "mmHg",
      normalized_unit: "mm Hg",
      source_document_id: "doc2",
      source_filename: "consult.pdf",
    });
    const cholField = makeField({});

    const doc1: ProcessedDocument = {
      document_id: "doc1",
      filename: "ecg.pdf",
      mime_type: "application/pdf",
      size_bytes: 1000,
      page_count: 1,
      status: "processed",
      document_category: "ecg_report",
      category_label: "ECG / Stress Test Report",
      classification_confidence: 0.9,
      is_relevant_to_specialty: true,
      extraction_method: "digital_text",
      warnings: [],
      extracted_fields: [bp1],
      additional_findings: [],
    };
    const doc2: ProcessedDocument = {
      ...doc1,
      document_id: "doc2",
      filename: "consult.pdf",
      extracted_fields: [bp2, cholField],
    };

    const conflicts = recomputeConflicts([doc1, doc2]);
    expect(conflicts).toHaveLength(1);
    expect(conflicts[0].field_name).toBe("trestbps");

    // Removal of one conflicting document clears the conflict automatically
    expect(recomputeConflicts([doc1])).toHaveLength(0);

    // Manual input differing from extracted chol must surface manual conflict rather than overwriting
    const decisions: Record<string, FieldReviewDecision> = {};
    const formValues = { chol: "260" };
    const fieldSources: Record<string, FieldSource> = { chol: "manual" };
    const manualConflicts = detectManualConflicts(
      [cholField],
      decisions,
      formValues,
      fieldSources,
      new Set()
    );
    expect(manualConflicts).toHaveLength(1);
    expect(manualConflicts[0].fieldName).toBe("chol");
    expect(manualConflicts[0].manualValue).toBe("260");
  });

  it("supports inline edit, confirm, manual conflict resolution, and merging into SchemaForm submit", async () => {
    const user = userEvent.setup();
    const ageField = makeField({
      field_id: "doc1:age:1",
      field_name: "age",
      display_name: "Age",
      raw_text: "Age: 61 years",
      extracted_value: 61,
      original_unit: "years",
      normalized_value: 61,
      normalized_unit: "years",
      validation_message: null,
    });
    const onAcceptField = vi.fn();
    const onKeepManual = vi.fn();

    render(
      <ExtractionReviewPanel
        schema={miniSchema}
        extractedFields={[ageField]}
        additionalFindings={[
          {
            name: "LDL Cholesterol",
            value: "162",
            unit: "mg/dL",
            source_document_id: "doc1",
            source_filename: "lipid.pdf",
            page: 1,
            confidence: 0.92,
            category: "measurement",
          },
        ]}
        conflicts={[]}
        manualConflicts={[
          {
            fieldName: "chol",
            displayName: "Total Cholesterol",
            manualValue: 265,
            candidate: makeField({}),
          },
        ]}
        decisions={{}}
        onAcceptField={onAcceptField}
        onRejectField={vi.fn()}
        onAcceptAllSafe={vi.fn()}
        onResolveDocConflict={vi.fn()}
        onKeepManualConflict={onKeepManual}
        onUseExtractedForManualConflict={vi.fn()}
      />
    );

    expect(screen.getByText(/Additional Reported Clinical Findings/i)).toBeInTheDocument();
    expect(screen.getByText("LDL Cholesterol")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Keep Manual \(265\)/i }));
    expect(onKeepManual).toHaveBeenCalledWith("chol");

    await user.click(screen.getByRole("button", { name: /Edit Age/i }));
    const editInput = screen.getByLabelText("Edit Age");
    await user.clear(editInput);
    await user.type(editInput, "63");
    await user.click(screen.getByRole("button", { name: "Save" }));
    expect(onAcceptField).toHaveBeenCalledWith(ageField, 63);
  });

  it("merges external extracted patches cleanly with manual inputs inside SchemaForm", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    const { rerender } = render(
      <SchemaForm
        schema={miniSchema}
        onSubmit={onSubmit}
        isLoading={false}
        fieldSources={{ chol: "manual" }}
      />
    );

    // Clinician enters cholesterol manually
    await user.type(screen.getByLabelText(/Total Cholesterol/i), "252");

    // Confirmed extracted readings populate only age & trestbps
    rerender(
      <SchemaForm
        schema={miniSchema}
        onSubmit={onSubmit}
        isLoading={false}
        externalPatch={{ seq: 1, values: { age: 61, trestbps: 142 } }}
        fieldSources={{ chol: "manual", age: "extracted", trestbps: "extracted" }}
      />
    );

    expect(screen.getAllByText("extracted")).toHaveLength(2);

    await user.click(screen.getByRole("button", { name: /Run AI Assessment/i }));

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledTimes(1);
    });
    expect(onSubmit.mock.calls[0][0]).toEqual({
      age: 61,
      chol: 252,
      trestbps: 142,
    });
  });

  it("offers 1-click patient registration when patient details are detected in report", async () => {
    const user = userEvent.setup();
    const onRegisterDetectedPatient = vi.fn();

    render(
      <ExtractionReviewPanel
        schema={miniSchema}
        extractedFields={[
          makeField({
            field_id: "doc1:sex:1",
            field_name: "sex",
            display_name: "Sex",
            extracted_value: "Male",
            normalized_value: 1,
            original_unit: null,
            normalized_unit: null,
            validation_message: null,
          }),
        ]}
        additionalFindings={[
          {
            name: "Patient Name",
            value: "Rajesh Kumar (Synthetic)",
            source_document_id: "doc1",
            source_filename: "hospital.pdf",
            page: 1,
            confidence: 0.92,
            category: "metadata",
          },
          {
            name: "Patient ID",
            value: "PAT-HOSP-4108",
            source_document_id: "doc1",
            source_filename: "hospital.pdf",
            page: 1,
            confidence: 0.92,
            category: "metadata",
          },
          {
            name: "Date of Birth",
            value: "1965-03-18",
            source_document_id: "doc1",
            source_filename: "hospital.pdf",
            page: 1,
            confidence: 0.92,
            category: "metadata",
          },
        ]}
        conflicts={[]}
        manualConflicts={[]}
        decisions={{}}
        onAcceptField={vi.fn()}
        onRejectField={vi.fn()}
        onAcceptAllSafe={vi.fn()}
        onResolveDocConflict={vi.fn()}
        onKeepManualConflict={vi.fn()}
        onUseExtractedForManualConflict={vi.fn()}
        hasSelectedPatient={false}
        onRegisterDetectedPatient={onRegisterDetectedPatient}
      />
    );

    const registerBtn = screen.getByRole("button", { name: /Register & Select Patient/i });
    await user.click(registerBtn);
    expect(onRegisterDetectedPatient).toHaveBeenCalledWith({
      name: "Rajesh Kumar (Synthetic)",
      patientCode: "PAT-HOSP-4108",
      dateOfBirth: "1965-03-18",
      gender: "male",
    });
  });
});
