import { Activity, Bone, Brain, HeartPulse, Microscope, Wind } from "lucide-react";
import type { SpecialtyIconName } from "../../lib/constants";

interface SpecialtyIconProps {
  name: SpecialtyIconName;
  size?: number;
  className?: string;
}

export function SpecialtyIcon({ name, size = 18, className }: SpecialtyIconProps) {
  const props = { size, strokeWidth: 1.75, className };

  switch (name) {
    case "heart":
      return <HeartPulse {...props} />;
    case "brain":
      return <Brain {...props} />;
    case "lungs":
      return <Wind {...props} />;
    case "bone":
      return <Bone {...props} />;
    case "microscope":
      return <Microscope {...props} />;
    default:
      return <Activity {...props} />;
  }
}
