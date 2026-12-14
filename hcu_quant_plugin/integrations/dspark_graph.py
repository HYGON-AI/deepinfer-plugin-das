# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from contextvars import ContextVar
from .bindings import bind

_INSTALLED = False
_CAPTURING = ContextVar('hcu_greedy_draft_capture', default=False)


def install(greedy, counts):
    global _INSTALLED
    if _INSTALLED:
        return
    from deepinfer.worker.dflash_cuda_graph_runner import DFlashCudaGraphRunner
    from deepinfer.worker.target_sampling_cuda_graph_runner import TargetSamplingCudaGraphRunner

    original_capture = DFlashCudaGraphRunner.capture
    original_replay = DFlashCudaGraphRunner.replay
    original_destroy = DFlashCudaGraphRunner.destroy

    original_target_capture = TargetSamplingCudaGraphRunner.capture
    original_target_replay = TargetSamplingCudaGraphRunner.replay
    original_target_destroy = TargetSamplingCudaGraphRunner.destroy

    def capture(runner, module, nextn_kv_caches, main_input_metadata,
                graph_memory_pool, graph_stream):
        original_capture(runner, module, nextn_kv_caches, main_input_metadata,
                         graph_memory_pool, graph_stream)
        if _CAPTURING.get():
            return
        alternate = DFlashCudaGraphRunner(runner.max_num_seqs, runner.do_sample)
        capture_token = _CAPTURING.set(True)
        greedy_token = greedy.set(True)
        try:
            alternate.capture(module, nextn_kv_caches, main_input_metadata,
                              graph_memory_pool, graph_stream)
        except BaseException:
            alternate.destroy()
            raise
        finally:
            greedy.reset(greedy_token)
            _CAPTURING.reset(capture_token)
        runner._hcu_greedy_runner = alternate

    def replay(runner, decode_input):
        alternate = getattr(runner, '_hcu_greedy_runner', None)
        use_greedy = alternate is not None and greedy.get()
        if runner.do_sample:
            counts['greedy_draft_replays' if use_greedy else 'generic_draft_replays'] += 1
        return original_replay(alternate if use_greedy else runner, decode_input)

    def destroy(runner):
        alternate = getattr(runner, '_hcu_greedy_runner', None)
        runner._hcu_greedy_runner = None
        if alternate is not None:
            original_destroy(alternate)
        original_destroy(runner)

    def target_capture(runner, target_sampling, mtp_info_pool, *, embedding,
                       hidden_states, graph_memory_pool, graph_stream):
        original_target_capture(
            runner, target_sampling, mtp_info_pool, embedding=embedding,
            hidden_states=hidden_states, graph_memory_pool=graph_memory_pool,
            graph_stream=graph_stream)
        if _CAPTURING.get():
            return
        alternate = TargetSamplingCudaGraphRunner(runner.max_batch_size)
        capture_token = _CAPTURING.set(True)
        greedy_token = greedy.set(True)
        try:
            alternate.capture(
                target_sampling, mtp_info_pool, embedding=embedding,
                hidden_states=hidden_states, graph_memory_pool=graph_memory_pool,
                graph_stream=graph_stream)
        except BaseException:
            alternate.destroy()
            raise
        finally:
            greedy.reset(greedy_token)
            _CAPTURING.reset(capture_token)
        runner._hcu_greedy_runner = alternate

    def target_replay(runner, hidden_states, driver_inputs, decode_inputs):
        alternate = getattr(runner, '_hcu_greedy_runner', None)
        use_greedy = alternate is not None and greedy.get()
        counts['greedy_target_replays' if use_greedy else 'generic_target_replays'] += 1
        return original_target_replay(alternate if use_greedy else runner,
                                      hidden_states, driver_inputs, decode_inputs)

    def target_destroy(runner):
        alternate = getattr(runner, '_hcu_greedy_runner', None)
        runner._hcu_greedy_runner = None
        if alternate is not None:
            original_target_destroy(alternate)
        original_target_destroy(runner)

    bind(DFlashCudaGraphRunner, 'capture', capture)
    bind(DFlashCudaGraphRunner, 'replay', replay)
    bind(DFlashCudaGraphRunner, 'destroy', destroy)
    bind(TargetSamplingCudaGraphRunner, 'capture', target_capture)
    bind(TargetSamplingCudaGraphRunner, 'replay', target_replay)
    bind(TargetSamplingCudaGraphRunner, 'destroy', target_destroy)
    _INSTALLED = True
