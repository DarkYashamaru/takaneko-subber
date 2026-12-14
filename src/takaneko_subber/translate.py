from __future__ import annotations

import json
import math
import re
from typing import Protocol, Sequence

from .contracts import Segment, TranslatedSegment
from .idol_context import IdolContext
from .progress import ProgressCallback, no_progress
from .settings import TranslationSettings


class ChatBackend(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> str: ...


class TranslationError(RuntimeError):
    pass


class LocalTranslator:
    _SPEAKER_LABEL = re.compile(r"\bSPEAKER[_ -]?\d+\b", re.IGNORECASE)
    _ORDINAL_PREFIX = re.compile(r"^\s*\d+\s*[.):：-]\s*")
    _NOTE_PREFIX = re.compile(
        r"^\s*(?:translation|note|explanation)\s*:\s*", re.IGNORECASE
    )

    def __init__(
        self,
        settings: TranslationSettings,
        context: IdolContext,
        backend: ChatBackend,
        progress: ProgressCallback | None = None,
    ) -> None:
        self.settings = settings
        self.context = context
        self.backend = backend
        self.progress = progress or no_progress

    def translate(self, segments: Sequence[Segment]) -> list[TranslatedSegment]:
        output: list[TranslatedSegment] = []
        total_batches = math.ceil(len(segments) / self.settings.batch_size)
        for start in range(0, len(segments), self.settings.batch_size):
            batch = list(segments[start : start + self.settings.batch_size])
            batch_number = start // self.settings.batch_size + 1
            self.progress(
                f"Translating batch {batch_number}/{total_batches} "
                f"(segments {start + 1}-{start + len(batch)})."
            )
            translations = self._translate_batch(
                batch,
                batch_number=batch_number,
                total_batches=total_batches,
            )
            output.extend(
                TranslatedSegment(
                    start=segment.start,
                    end=segment.end,
                    source_text=segment.text,
                    translated_text=translation,
                    speaker_id=segment.speaker_id,
                )
                for segment, translation in zip(batch, translations)
            )
            self.progress(
                f"Translation batch {batch_number}/{total_batches} complete."
            )
        if len(output) != len(segments):
            raise TranslationError("translation changed the segment count")
        return output

    def _translate_batch(
        self,
        batch: list[Segment],
        *,
        batch_number: int,
        total_batches: int,
    ) -> list[str]:
        translations: list[str | None] = [None] * len(batch)
        model_batch: list[Segment] = []
        model_positions: list[int] = []
        for index, segment in enumerate(batch):
            if self._requires_translation(segment.text):
                model_batch.append(segment)
                model_positions.append(index)
            else:
                translations[index] = segment.text.strip()

        passthrough_count = len(batch) - len(model_batch)
        if passthrough_count:
            self.progress(
                f"Preserving {passthrough_count} numeric/punctuation-only cue(s) "
                f"in translation batch {batch_number}/{total_batches}."
            )
        if model_batch:
            model_translations = self._translate_model_batch(
                model_batch,
                batch_number=batch_number,
                total_batches=total_batches,
            )
            for position, translation in zip(model_positions, model_translations):
                translations[position] = translation

        if any(item is None for item in translations):
            raise TranslationError("translation batch mapping is incomplete")
        return [str(item) for item in translations]

    def _translate_model_batch(
        self,
        batch: list[Segment],
        *,
        batch_number: int,
        total_batches: int,
    ) -> list[str]:
        for attempt in range(self.settings.max_retries + 1):
            try:
                return self._request(batch, strict=attempt > 0)
            except (json.JSONDecodeError, TranslationError):
                if attempt == self.settings.max_retries:
                    break
                self.progress(
                    f"Translation batch {batch_number}/{total_batches} failed "
                    f"validation; retrying with the strict prompt "
                    f"({attempt + 1}/{self.settings.max_retries})."
                )

        self.progress(
            f"Translation batch {batch_number}/{total_batches} still failed; "
            f"falling back to {len(batch)} line-by-line request(s)."
        )
        translations: list[str] = []
        for index, segment in enumerate(batch, 1):
            self.progress(
                f"Line-by-line fallback {index}/{len(batch)} for translation "
                f"batch {batch_number}/{total_batches}."
            )
            try:
                translations.extend(self._request([segment], strict=True))
            except (json.JSONDecodeError, TranslationError) as error:
                raise TranslationError(
                    f"line-by-line translation failed for: {segment.text} ({error})"
                ) from error
        return translations

    @staticmethod
    def _requires_translation(text: str) -> bool:
        return bool(re.search(r"[A-Za-z一-龯ぁ-んァ-ヶー]", text))

    def _request(self, batch: list[Segment], *, strict: bool) -> list[str]:
        content = self.backend.chat(self.build_messages(batch, strict=strict))
        parsed = json.loads(content)
        if not isinstance(parsed, list) or not all(
            isinstance(item, str) and item.strip() for item in parsed
        ):
            raise TranslationError("model output is not an array of non-empty strings")
        if len(parsed) != len(batch):
            raise TranslationError(
                f"expected {len(batch)} translations, received {len(parsed)}"
            )
        cleaned = [item.strip() for item in parsed]
        for segment, translation in zip(batch, cleaned):
            self._validate_output_shape(translation)
            self._validate_terminology(segment.text, translation)
        return cleaned

    def _validate_output_shape(self, translation: str) -> None:
        if self._SPEAKER_LABEL.search(translation):
            raise TranslationError("translation included a speaker label")
        if self._ORDINAL_PREFIX.match(translation):
            raise TranslationError("translation included an ordinal prefix")
        if self._NOTE_PREFIX.match(translation):
            raise TranslationError("translation included an explanatory prefix")

    def _validate_terminology(self, source_text: str, translation: str) -> None:
        for source, target in self.context.translation_hints:
            if source in source_text and target.casefold() not in translation.casefold():
                raise TranslationError(
                    f"translation did not preserve '{source}' as '{target}'"
                )

    def build_messages(
        self, batch: Sequence[Segment], *, strict: bool = False
    ) -> list[dict[str, str]]:
        strict_note = (
            " This is a retry: return only the JSON array with exactly the requested count."
            if strict
            else ""
        )
        required_terms = {
            (source, target)
            for segment in batch
            for source, target in self.context.translation_hints
            if source in segment.text
        }
        required_note = ""
        if required_terms:
            required_lines = "\n".join(
                f"- {source} => {target}. If present in the source, the English "
                f"string MUST contain the exact text: {target}"
                for source, target in sorted(required_terms)
            )
            required_note = f"\n\nRequired terminology for this batch:\n{required_lines}"
        system = (
            "Translate Japanese idol-stream subtitles into concise, natural English. "
            "Preserve idol and group names, nicknames, song titles, honorific nuance, "
            "jokes, casual speech, and a warm fan-facing tone. Translate only what is "
            "explicitly present in each Japanese line. Never infer a person's identity, "
            "name, group, or surrounding facts. When the source is ambiguous or garbled, "
            "use a conservative literal translation rather than inventing context. Do not "
            "add speaker labels, numbering, notes, or explanations. Return a JSON array "
            "containing exactly one English string "
            f"for each numbered input line, in the same order.{strict_note}\n\n"
            f"{required_note.lstrip()}"
        )
        lines = "\n".join(
            f"{index}. {segment.text}"
            for index, segment in enumerate(batch, 1)
        )
        user = (
            f"Translate these {len(batch)} {self.settings.source_language} subtitle "
            f"lines to {self.settings.target_language}:\n{lines}"
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
