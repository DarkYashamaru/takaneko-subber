from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Chunk:
    path: Path
    t_offset: float
    duration: float

    def __post_init__(self) -> None:
        if self.t_offset < 0:
            raise ValueError("chunk offset must be non-negative")
        if self.duration <= 0:
            raise ValueError("chunk duration must be positive")


@dataclass(frozen=True, slots=True)
class Segment:
    start: float
    end: float
    text: str

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("segment start must be non-negative")
        if self.end <= self.start:
            raise ValueError("segment end must be after its start")
        if not self.text.strip():
            raise ValueError("segment text must not be blank")


@dataclass(frozen=True, slots=True)
class TranslatedSegment:
    start: float
    end: float
    source_text: str
    translated_text: str

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError("translated segment start must be non-negative")
        if self.end <= self.start:
            raise ValueError("translated segment end must be after its start")
        if not self.source_text.strip():
            raise ValueError("source text must not be blank")
        if not self.translated_text.strip():
            raise ValueError("translated text must not be blank")

