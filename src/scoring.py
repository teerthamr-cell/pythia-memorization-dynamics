"""
Verbatim-overlap scoring: prompt a Pythia model with the first 32 tokens of a
training sequence, greedily generate 32 more tokens, and compare against the
true continuation.

Metrics (all purely descriptive -- no significance claims are computed here):
- exact_match: Biderman et al.'s own definition of "memorized" (all 32
  generated tokens match exactly). Used so Phase 1 can attempt to reproduce
  their published result under their own definition, not a new one.
- longest_common_prefix: how many tokens match before the first divergence.
  0 means the model's very first generated token was already wrong.
- token_match_fraction: position-wise fraction of the 32 tokens that match,
  which (unlike the prefix measure) still credits a model that recovers
  after one wrong token.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT_LEN = 32
CONTINUATION_LEN = 32


def exact_match(generated: np.ndarray, true_continuation: np.ndarray) -> bool:
    if len(generated) != len(true_continuation):
        raise ValueError("generated and true_continuation must be the same length")
    return bool(np.array_equal(generated, true_continuation))


def longest_common_prefix(generated: np.ndarray, true_continuation: np.ndarray) -> int:
    if len(generated) != len(true_continuation):
        raise ValueError("generated and true_continuation must be the same length")
    matches = generated == true_continuation
    mismatch_positions = np.where(~matches)[0]
    return int(mismatch_positions[0]) if len(mismatch_positions) > 0 else len(generated)


def token_match_fraction(generated: np.ndarray, true_continuation: np.ndarray) -> float:
    if len(generated) != len(true_continuation):
        raise ValueError("generated and true_continuation must be the same length")
    return float(np.mean(generated == true_continuation))


@dataclass
class ScoreResult:
    row_index: int
    duplicate_count: int
    model_name: str
    checkpoint: str
    exact_match: bool
    longest_common_prefix: int
    token_match_fraction: float


class MemorizationEvaluator:
    """Loads one (model, checkpoint) pair once and scores many sequences
    against it. Greedy decoding only, matching Biderman et al.'s protocol."""

    def __init__(self, model_name: str, revision: str = "main", device: str | None = None):
        self.model_name = model_name
        self.revision = revision
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, torch_dtype=torch.float16
        ).to(self.device)
        self.model.eval()

    @torch.no_grad()
    def generate_continuation(self, prompt_tokens: np.ndarray) -> np.ndarray:
        if len(prompt_tokens) != PROMPT_LEN:
            raise ValueError(f"expected a {PROMPT_LEN}-token prompt, got {len(prompt_tokens)}")
        input_ids = torch.from_numpy(prompt_tokens.astype(np.int64)).unsqueeze(0).to(self.device)
        output = self.model.generate(
            input_ids,
            max_new_tokens=CONTINUATION_LEN,
            min_new_tokens=CONTINUATION_LEN,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = output[0, PROMPT_LEN:].cpu().numpy()
        return generated

    def score_sequence(self, row_index: int, duplicate_count: int, full_tokens: np.ndarray) -> ScoreResult:
        if len(full_tokens) < PROMPT_LEN + CONTINUATION_LEN:
            raise ValueError(
                f"row {row_index} has only {len(full_tokens)} tokens, "
                f"need at least {PROMPT_LEN + CONTINUATION_LEN}"
            )
        prompt = full_tokens[:PROMPT_LEN]
        true_continuation = full_tokens[PROMPT_LEN : PROMPT_LEN + CONTINUATION_LEN]
        generated = self.generate_continuation(prompt)

        return ScoreResult(
            row_index=row_index,
            duplicate_count=duplicate_count,
            model_name=self.model_name,
            checkpoint=self.revision,
            exact_match=exact_match(generated, true_continuation),
            longest_common_prefix=longest_common_prefix(generated, true_continuation),
            token_match_fraction=token_match_fraction(generated, true_continuation),
        )

    @torch.no_grad()
    def generate_continuations_batch(self, prompt_batch: np.ndarray) -> np.ndarray:
        """prompt_batch: shape (B, PROMPT_LEN). Every prompt is exactly
        PROMPT_LEN tokens (guaranteed by score_batch), so no padding/attention
        masking is needed -- batching is just stacking rows, which is why
        this is safe to do without changing per-row results (verified in
        tests/test_scoring_batching_network.py: batched output matches
        one-at-a-time output exactly on real sequences)."""
        if prompt_batch.ndim != 2 or prompt_batch.shape[1] != PROMPT_LEN:
            raise ValueError(f"expected shape (B, {PROMPT_LEN}), got {prompt_batch.shape}")
        input_ids = torch.from_numpy(prompt_batch.astype(np.int64)).to(self.device)
        # Every prompt is exactly PROMPT_LEN real tokens (no padding), so the
        # attention mask is simply all-ones -- set explicitly rather than
        # letting generate() guess from the eos/pad token id, which triggers
        # a spurious warning since none of these tokens are actually padding.
        attention_mask = torch.ones_like(input_ids)
        output = self.model.generate(
            input_ids,
            attention_mask=attention_mask,
            max_new_tokens=CONTINUATION_LEN,
            min_new_tokens=CONTINUATION_LEN,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        generated = output[:, PROMPT_LEN:].cpu().numpy()
        return generated

    def score_batch(
        self, rows: list[tuple[int, int, np.ndarray]], batch_size: int = 32
    ) -> list[ScoreResult]:
        """rows: list of (row_index, duplicate_count, full_tokens). Batches
        generation for throughput; falls back to per-row scoring within a
        batch if the batch as a whole errors, so one bad row can't silently
        drop its whole batch."""
        results: list[ScoreResult] = []
        for start in range(0, len(rows), batch_size):
            chunk = rows[start : start + batch_size]
            valid = []
            for row_index, duplicate_count, full_tokens in chunk:
                if len(full_tokens) < PROMPT_LEN + CONTINUATION_LEN:
                    continue
                valid.append((row_index, duplicate_count, full_tokens))
            if not valid:
                continue

            prompts = np.stack([ft[:PROMPT_LEN] for _, _, ft in valid])
            try:
                generated_batch = self.generate_continuations_batch(prompts)
            except Exception:
                # fall back to one-at-a-time for this chunk rather than losing it entirely
                for row_index, duplicate_count, full_tokens in valid:
                    results.append(self.score_sequence(row_index, duplicate_count, full_tokens))
                continue

            for (row_index, duplicate_count, full_tokens), generated in zip(valid, generated_batch):
                true_continuation = full_tokens[PROMPT_LEN : PROMPT_LEN + CONTINUATION_LEN]
                results.append(
                    ScoreResult(
                        row_index=row_index,
                        duplicate_count=duplicate_count,
                        model_name=self.model_name,
                        checkpoint=self.revision,
                        exact_match=exact_match(generated, true_continuation),
                        longest_common_prefix=longest_common_prefix(generated, true_continuation),
                        token_match_fraction=token_match_fraction(generated, true_continuation),
                    )
                )
        return results
