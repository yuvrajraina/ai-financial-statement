from __future__ import annotations

import json
import re
from typing import Iterable

import requests


class OllamaLabelMapper:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", timeout_seconds: float = 8.0):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def map_label(
        self,
        label: str,
        context_labels: Iterable[str],
        valid_codes: set[str],
    ) -> tuple[str | None, float] | None:
        prompt = self._build_prompt(label=label, context_labels=context_labels, valid_codes=sorted(valid_codes))
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0},
        }
        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout_seconds,
            )
            if response.status_code != 200:
                return None
            body = response.json()
            text = str(body.get("response", "")).strip()
        except Exception:
            return None

        parsed_code = self._extract_code(text)
        if parsed_code in valid_codes:
            return parsed_code, 0.72
        return None

    @staticmethod
    def _build_prompt(label: str, context_labels: Iterable[str], valid_codes: list[str]) -> str:
        context = "\n".join(f"- {lbl}" for lbl in list(context_labels)[:20])
        valid = ", ".join(valid_codes)
        return (
            "Map the financial line item to exactly one canonical code.\n"
            f"Canonical codes: {valid}\n"
            f"Line item: {label}\n"
            "Nearby line items:\n"
            f"{context}\n"
            'Return JSON only, exactly in this format: {"code":"<code-or-unknown>"}'
        )

    @staticmethod
    def _extract_code(model_output: str) -> str | None:
        if not model_output:
            return None
        try:
            data = json.loads(model_output)
            code = data.get("code")
            if isinstance(code, str):
                return code.strip()
        except Exception:
            pass

        match = re.search(r"\{.*\}", model_output, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                code = data.get("code")
                if isinstance(code, str):
                    return code.strip()
            except Exception:
                return None
        return None
