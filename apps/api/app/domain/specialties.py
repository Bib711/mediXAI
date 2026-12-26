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
    Specialty(
        "cardiology",
        "Cardiology",
        "Clinical parameters & 12-lead ECG",
        "active",
        "Cardiovascular screening via tabular clinical parameters and 12-lead digital ECG (research only).",
    ),
    Specialty(
        "pulmonology",
        "Pulmonology",
        "Medical imaging",
        "planned",
        "Chest X-ray thoracic screening research demo (not for clinical use).",
    ),
    Specialty(
        "osteology",
        "Osteology",
        "Limb & joint X-ray imaging",
        "planned",
        "Fracture, knee osteoarthritis (KL 0–4), and bone tumor research screening.",
    ),
)
