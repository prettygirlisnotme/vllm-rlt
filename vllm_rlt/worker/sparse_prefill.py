"""Accumulate FlashLoop scores across synchronous WCPB fragments."""

import torch

from vllm_rlt.worker.active_rows import PrefillSelections, SelectionWindows


class SparsePrefillState:
    def __init__(self, windows: SelectionWindows):
        self.selections = PrefillSelections(windows)
        self._partial: dict[tuple[str, int, int], torch.Tensor] = {}

    def observe(self, batch, before, after):
        """Publish the next loop's selection once its full prompt window has run."""
        windows = self.selections.windows
        offset = 0
        for span in batch.spans:
            rows = slice(offset, offset + span.token_count)
            offset += span.token_count
            target = span.depth + 1
            if (
                span.chunk_start is None
                or target >= len(windows.config.retention_by_loop)
                or not windows.sparse(target)
            ):
                continue

            current = after[rows].float()
            scores = torch.linalg.vector_norm(current - before[rows].float(), dim=-1)
            scores /= torch.linalg.vector_norm(current, dim=-1).clamp_min(1e-12)

            # WCPB emits spans in absolute position order at each depth and
            # clips every recurrent span to one selection window.
            local = span.token_start % windows.window
            start = span.token_start - local
            length = windows.window_len(len(span.request.prompt_token_ids), start)
            if span.token_count != length:
                key = (span.request.request_id, start, target)
                if local == 0:
                    self._partial[key] = scores.new_empty(length)
                end = local + span.token_count
                self._partial[key][local:end].copy_(scores)
                if end < length:
                    continue
                scores = self._partial.pop(key)
            self.selections.select(span.request, start, target, scores)

    def release(self, request_id):
        self.selections.release(request_id)
        for key in [key for key in self._partial if key[0] == request_id]:
            del self._partial[key]
