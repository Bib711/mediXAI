import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ThemeProvider } from "../../contexts/ThemeContext";
import { PredictionResultCard } from "./PredictionResultCard";
import type { PredictionData } from "../../api/types";

describe("PredictionResultCard", () => {
  it("labels probability honestly and displays low-probability alert + clinical disclaimer", () => {
    const prediction: PredictionData = {
      label: "Heart Disease Detected",
      prediction_class: 1,
      probabilities: { no_disease: 0.42, disease: 0.58 },
      probability_display: 0.58,
      low_confidence_flag: true,
      flag_threshold: 0.65,
    };

    render(
      <ThemeProvider>
        <PredictionResultCard
          prediction={prediction}
          specialty="cardiology"
          modelVersion="1.0.0"
        />
      </ThemeProvider>
    );

    expect(screen.getByText("Heart Disease Detected")).toBeInTheDocument();
    expect(screen.getByText("Predicted Probability")).toBeInTheDocument();
    expect(screen.getByText("Low-Probability Flag Triggered")).toBeInTheDocument();
    expect(screen.getByText(/Experimental clinical decision support/i)).toBeInTheDocument();
  });
});
