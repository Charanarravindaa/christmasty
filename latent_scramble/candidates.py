"""Candidate-token generators for substitution."""
from __future__ import annotations

import re

import torch


_SINGLE_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z\-]*$")


class WordNetCandidates:
    """Synonym candidates from WordNet. Lazy-loads the corpus on first use."""

    def __init__(self) -> None:
        import nltk

        try:
            nltk.data.find("corpora/wordnet")
        except LookupError:
            nltk.download("wordnet", quiet=True)
            nltk.download("omw-1.4", quiet=True)
        from nltk.corpus import wordnet

        self._wn = wordnet

    def for_word(self, word: str, max_candidates: int = 8) -> list[str]:
        seen = {word.lower()}
        out: list[str] = []
        for syn in self._wn.synsets(word):
            for lemma in syn.lemmas():
                name = lemma.name().replace("_", " ").strip()
                low = name.lower()
                if low in seen:
                    continue
                if not _SINGLE_WORD_RE.match(name):
                    continue
                seen.add(low)
                out.append(name)
                if len(out) >= max_candidates:
                    return out
        return out


class MaskedLMCandidates:
    """In-context candidates from a masked-language model (default: bert-base-uncased)."""

    def __init__(
        self,
        model_id: str = "bert-base-uncased",
        device: str | None = None,
    ) -> None:
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForMaskedLM.from_pretrained(model_id).to(self.device).eval()
        self.mask_token = self.tokenizer.mask_token

    @torch.no_grad()
    def for_word_in_context(
        self, text: str, char_start: int, char_end: int, max_candidates: int = 8
    ) -> list[str]:
        masked = text[:char_start] + self.mask_token + text[char_end:]
        enc = self.tokenizer(
            masked, return_tensors="pt", truncation=True, max_length=512
        ).to(self.device)
        mask_positions = (enc.input_ids[0] == self.tokenizer.mask_token_id).nonzero(
            as_tuple=True
        )[0]
        if mask_positions.numel() == 0:
            return []
        pos = int(mask_positions[0])
        logits = self.model(**enc).logits[0, pos]
        top = torch.topk(logits, k=max_candidates * 4).indices.tolist()
        original_lower = text[char_start:char_end].lower()
        out: list[str] = []
        seen = {original_lower}
        for tok_id in top:
            tok = self.tokenizer.decode([tok_id]).strip()
            if not tok or tok.lower() in seen:
                continue
            if not _SINGLE_WORD_RE.match(tok):
                continue
            seen.add(tok.lower())
            out.append(tok)
            if len(out) >= max_candidates:
                break
        return out
