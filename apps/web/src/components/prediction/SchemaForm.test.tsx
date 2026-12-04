import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { SchemaForm } from "./SchemaForm";
import type { SpecialtySchema } from "../../api/types";

const sampleSchema: SpecialtySchema = {
  title: "Test Assessment",
  type: "object",
  required: ["age", "cp"],
  properties: {
    age: {
      title: "Age",
      type: "number",
      minimum: 1,
      maximum: 120,
      description: "Age in years",
      "ui:group": "Demographics",
      "ui:unit": "years",
    },
    cp: {
      title: "Chest Pain Type",
      type: "integer",
      minimum: 1,
      maximum: 4,
      "ui:group": "Symptoms",
      "ui:widget": "select",
      "ui:options": {
        "1": "Typical Angina",
        "4": "Asymptomatic",
      },
    },
  },
};

describe("SchemaForm", () => {
  it("renders groups, units, ui:options selects, and validates numeric range", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();

    render(<SchemaForm schema={sampleSchema} onSubmit={onSubmit} isLoading={false} />);

    expect(screen.getByText("Demographics")).toBeInTheDocument();
    expect(screen.getByText("Symptoms")).toBeInTheDocument();
    expect(screen.getByText("(years)")).toBeInTheDocument();

    await user.type(screen.getByLabelText(/Age/i), "150");
    await user.selectOptions(screen.getByLabelText(/Chest Pain Type/i), "4");
    await user.click(screen.getByRole("button", { name: /Run AI Assessment/i }));

    expect(await screen.findByText(/Maximum allowed is 120/i)).toBeInTheDocument();
    expect(onSubmit).not.toHaveBeenCalled();

    await user.clear(screen.getByLabelText(/Age/i));
    await user.type(screen.getByLabelText(/Age/i), "63");
    await user.click(screen.getByRole("button", { name: /Run AI Assessment/i }));

    await waitFor(() => {
      expect(onSubmit).toHaveBeenCalledWith({ age: 63, cp: 4 });
    });
  });

  it("prevents duplicate submission while loading", () => {
    render(<SchemaForm schema={sampleSchema} onSubmit={vi.fn()} isLoading={true} />);
    expect(screen.getByRole("button", { name: /Running Assessment/i })).toBeDisabled();
  });
});
