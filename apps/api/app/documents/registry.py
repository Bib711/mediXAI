"""Plugin registry mapping clinical specialties to their document extractors."""
from app.core.errors import SpecialtyNotFoundError
from app.documents.contracts import SpecialtyDocumentExtractor, SpecialtyDocumentProfile


class DocumentExtractorRegistry:
    """Central registry for specialty-specific document intelligence extractors."""

    def __init__(self) -> None:
        self._extractors: dict[str, SpecialtyDocumentExtractor] = {}

    def register(self, extractor: SpecialtyDocumentExtractor) -> None:
        """Register or replace the document extractor for a specialty."""
        self._extractors[extractor.specialty] = extractor

    def get(self, specialty: str) -> SpecialtyDocumentExtractor:
        """Retrieve a specialty's document extractor or raise SpecialtyNotFoundError."""
        if specialty not in self._extractors:
            raise SpecialtyNotFoundError(
                f"Document extraction is not configured for specialty '{specialty}'."
            )
        return self._extractors[specialty]

    def has(self, specialty: str) -> bool:
        """Return True when document extraction is available for the specialty."""
        return specialty in self._extractors

    def list_profiles(self) -> list[SpecialtyDocumentProfile]:
        """Return capability profiles for all registered document extractors."""
        return [ext.get_profile() for ext in self._extractors.values()]


document_registry = DocumentExtractorRegistry()
