from dataclasses import dataclass


@dataclass(frozen=True)
class Specialty:
    id: str
    name: str
    modality: str
    status: str
    description: str


SPECIALTIES = (
    Specialty("neurology", "Neurology", "Medical imaging", "planned", "Brain MRI task to be selected."),
    Specialty("cardiology", "Cardiology", "Structured clinical data", "planned", "Cardiovascular task to be selected."),
    Specialty("pulmonology", "Pulmonology", "Medical imaging", "planned", "Chest X-ray task to be selected."),
    Specialty("osteology", "Osteology", "Imaging or structured data", "not_configured", "Target condition is not yet selected."),
)
