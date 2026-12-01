import pytest
import torch

from tests.helpers import tiny_ouro_config
from vllm_rlt import LLM, CacheConfig, SamplingParams, SchedulerConfig, TokenSparsePrefillConfig
from vllm_rlt.engine.stage_engine import StageEngine
from vllm_rlt.models.ouro import OuroForCausalLM
from vllm_rlt.request import RequestPhase


def test_mixed_prefill_executes_only_budgeted_recurrent_rows():
    torch.manual_seed(123)
    model = OuroForCausalLM(tiny_ouro_config())
    engine = StageEngine(
        model,
        cache_config=CacheConfig(num_blocks=256, block_size=2),
        scheduler_config=SchedulerConfig(
            mode="mixed", max_num_seqs=4, max_num_batched_tokens=3, prefill_chunk_size=4
        ),
        token_sparse_prefill_config=TokenSparsePrefillConfig(
            enabled=True, selection_window=4, retention_by_loop=(1.0, 1.0, 0.5, 0.25)
        ),
    )
    observed = []
    hook = model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
        lambda _, inputs: observed.append(inputs[0].shape[0])
    )
    finished = set()
    sparse_mixed = False
    try:
        for rid, length, outputs in (("long", 26, 1), ("short", 6, 12)):
            engine.add_request(
                rid,
                list(range(1, length + 1)),
                SamplingParams(
                    max_tokens=outputs, min_loops=1, max_loops=1, temperature=0, ignore_eos=True
                ),
            )
        for _ in range(240):
            if not engine.has_unfinished_requests():
                break
            observed.clear()
            finished.update(output.request_id for output in engine.step() if output.finished)
            batch = engine.last_schedule
            if batch is None or not any(
                batch.phase_for(item) == RequestPhase.PREFILLING_RECURRENT
                for item in batch.requests
            ):
                continue
            charged = sum(
                engine.scheduler._execution_row_cost(item, batch.phase_for(item))
                for item in batch.requests
            )
            assert sum(observed) <= charged <= 3
            logical = sum(item.token_count for item in batch.requests)
            sparse_mixed |= batch.is_mixed and sum(observed) < logical
        assert finished == {"long", "short"}
        assert sparse_mixed
    finally:
        hook.remove()
        engine.close()


def test_public_llm_passes_sparse_config_to_worker_with_auto_backend():
    torch.manual_seed(123)
    model = OuroForCausalLM(tiny_ouro_config())
    with LLM(
        model,
        max_loops=4,
        attention_backend="auto",
        cache_config=CacheConfig(num_blocks=128, block_size=2),
        scheduler_config=SchedulerConfig(
            mode="mixed", max_num_batched_tokens=3, prefill_chunk_size=4
        ),
        token_sparse_prefill_config=TokenSparsePrefillConfig(
            enabled=True, selection_window=4, retention_by_loop=(1.0, 1.0, 0.5, 0.25)
        ),
    ) as llm:
        output = llm.generate(
            [[1, 2, 3, 4, 5, 6]],
            SamplingParams(max_tokens=2, temperature=0, ignore_eos=True),
        )
    assert len(output) == 1
    assert len(output[0].token_ids) == 2
    assert output[0].finished


@pytest.mark.parametrize("option", ["adaptive", "fp8"])
def test_sparse_rejects_unintegrated_main_storage_and_query_layouts(option):
    scheduler = SchedulerConfig(
        mode="mixed",
        wavefront_chunked_prefill=True,
        adaptive_wavefront_prefill=option == "adaptive",
        prefill_chunk_size=4,
    )
    with pytest.raises(ValueError, match="token-sparse prefill requires"):
        StageEngine(
            OuroForCausalLM(tiny_ouro_config()),
            scheduler_config=scheduler,
            cache_config=CacheConfig(kv_cache_dtype="fp8_e4m3" if option == "fp8" else "auto"),
            token_sparse_prefill_config=TokenSparsePrefillConfig(enabled=True, selection_window=4),
        )


def test_packed_dense_loops_record_source_kv_before_sparse_inheritance():
    from dataclasses import replace

    from vllm_rlt.kernels.paged_attention import TorchPagedAttention

    class PackedReference(TorchPagedAttention):
        def prefill(self, q, keys, values, tables, lengths, cumulative, maximum, **kwargs):
            owners, contexts = [], []
            for owner, (start, end) in enumerate(zip(cumulative[:-1], cumulative[1:])):
                count = int(end - start)
                owners.extend([owner] * count)
                contexts.extend(range(int(lengths[owner]) - count + 1, int(lengths[owner]) + 1))
            return self(
                q, keys, values, tables[owners], torch.tensor(contexts, dtype=torch.int32), **kwargs
            )

    def run(packed):
        torch.manual_seed(123)
        engine = StageEngine(
            OuroForCausalLM(tiny_ouro_config()),
            cache_config=CacheConfig(num_blocks=128, block_size=2),
            scheduler_config=SchedulerConfig(
                mode="mixed", max_num_batched_tokens=3, prefill_chunk_size=4
            ),
            token_sparse_prefill_config=TokenSparsePrefillConfig(
                enabled=True, selection_window=4, retention_by_loop=(1.0, 1.0, 0.5, 0.25)
            ),
        )
        cache = engine.cache_manager
        if packed:
            cache.attention.capabilities = replace(
                cache.attention.capabilities, packed_prefill=True
            )
            cache.attention.kernel = PackedReference()
        writes, layouts, inherited, selections, outputs = [], [], [], [], []
        write = cache._write_prepared
        inherit = cache.inherit_rows
        select = engine.model_runner.sparse_prefill.selections.publish
        store = engine.model_runner._store_hidden

        def write_rows(layer, batch, key, value):
            writes.append(
                (batch.cu_seqlens_q is not None, tuple(depth for _, depth, _ in batch.rows))
            )
            return write(layer, batch, key, value)

        def inherit_rows(ids, depths, positions):
            assert all(
                cache.token_written(rid, pos, depth - 1)
                for rid, depth, pos in zip(ids, depths, positions)
            )
            inherited.extend(zip(depths, positions))
            return inherit(ids, depths, positions)

        def publish(request, start, depth, active):
            selections.append((start, depth, tuple(active)))
            return select(request, start, depth, active)

        def store_hidden(batch, hidden, prepared):
            if prepared.active_rows is not None:
                layouts.append((prepared.active_rows.dense, prepared.kv.cu_seqlens_q is not None))
            return store(batch, hidden, prepared)

        cache._write_prepared = write_rows
        cache.inherit_rows = inherit_rows
        engine.model_runner.sparse_prefill.selections.publish = publish
        engine.model_runner._store_hidden = store_hidden
        try:
            engine.add_request(
                "prompt",
                [1, 2, 3, 4, 5, 6],
                SamplingParams(max_tokens=1, temperature=0, ignore_eos=True),
            )
            while engine.has_unfinished_requests():
                outputs.extend(out.token_ids for out in engine.step() if out.finished)
            assert inherited
            if packed:
                assert {0, 1} <= {
                    depth for is_packed, rows in writes if is_packed for depth in rows
                }
                assert any(not dense for dense, _ in layouts)
                assert all(not is_packed for dense, is_packed in layouts if not dense)
            return outputs, selections
        finally:
            engine.close()

    assert run(True) == run(False)
