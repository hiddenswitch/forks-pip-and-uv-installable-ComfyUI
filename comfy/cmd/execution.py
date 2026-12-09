from __future__ import annotations
from .main_pre import tracer

from contextlib import nullcontext
from enum import Enum
from os import PathLike
from typing import List
from typing import Literal
from typing import Optional
import asyncio
import copy
import heapq
import inspect
import json
import logging
import os
import sys
import threading
import time
import traceback
import typing
import uuid

from opentelemetry.trace import Status
from opentelemetry.trace import StatusCode
from opentelemetry.trace import get_current_span
from typing_extensions import NamedTuple
from typing_extensions import NotRequired
from typing_extensions import TypedDict
import comfy_aimdo
import comfy_aimdo.model_vbar
import torch

from .. import interruption
from .. import memory_management
from .. import model_management
from .. import model_patcher as model_patcher_module
from .. import model_prefetch
from .. import system_memory
from ..cli_args_types import LatentPreviewMethod
from ..component_model.abstract_prompt_queue import AbstractPromptQueue
from ..component_model.executor_types import ComboOptions
from ..component_model.executor_types import ExecutionErrorMessage
from ..component_model.executor_types import ExecutionInterruptedMessage
from ..component_model.executor_types import ExecutionResult
from ..component_model.executor_types import ExecutorToClientProgress
from ..component_model.executor_types import FormattedValue
from ..component_model.executor_types import HistoryResultDict
from ..component_model.executor_types import NodeErrorsDictValue
from ..component_model.executor_types import RecursiveExecutionErrorDetails
from ..component_model.executor_types import RecursiveExecutionErrorDetailsInterrupted
from ..component_model.executor_types import RecursiveExecutionTuple
from ..component_model.executor_types import ValidateInputsTuple
from ..component_model.executor_types import ValidationErrorDict
from ..component_model.executor_types import ValidationErrorExtraInfoDict
from ..component_model.executor_types import ValidationTuple
from ..component_model.files import canonicalize_path
from ..component_model.module_property import create_module_properties
from ..component_model.node_traceback import filter_traceback
from ..component_model.node_traceback import format_node_exception
from ..component_model.node_traceback import suppress_error_stack_trace
from ..component_model.queue_types import public_queue_tuple
from ..component_model.queue_types import AbstractPromptQueueGetCurrentQueueItems
from ..component_model.queue_types import ExecutionStatus
from ..component_model.queue_types import ExecutionStatusAsDict
from ..component_model.queue_types import HistoryEntry
from ..component_model.queue_types import MAXIMUM_HISTORY_SIZE
from ..component_model.queue_types import QueueItem
from ..component_model.queue_types import QueueTuple
from ..execution_context import context_execute_node
from ..execution_context import context_execute_prompt
from ..execution_context import context_set_execution_list_and_inputs
from ..execution_context import current_execution_context
from ..execution_ext import should_panic_on_exception
from ..internal_logging import detail
from ..node_requests_caching import use_requests_caching
from ..nodes.package_typing import CustomNode
from ..nodes.package_typing import FloatSpecOptions
from ..nodes.package_typing import InputTypeSpec
from ..nodes.package_typing import IntSpecOptions
from ..nodes_context import get_nodes
from ..app.assets.manager import AssetManager
from ..app.assets.manager import NoAssets
from comfy_api.internal import _ComfyNodeInternal
from comfy_api.internal import _NodeOutputInternal
from comfy_api.internal import first_real_override
from comfy_api.internal import is_class
from comfy_api.internal import make_locked_method_func
from comfy_api.latest import _io
from comfy_api.latest import io
from comfy_compatibility.vanilla import vanilla_environment_node_execution_hooks
from comfy_execution.asset_enrichment import emit_cached_output
from comfy_execution.asset_enrichment import register_executed_outputs
from comfy_execution.asset_enrichment import take_asset_previews
from comfy_execution.utils import current_prompt_id
from comfy_execution.media_enrichment import enrich_output_with_media_metadata
from comfy_execution.cache_provider import _get_cache_providers
from comfy_execution.cache_provider import _has_cache_providers
from comfy_execution.cache_provider import _logger as _cache_logger
from comfy_execution.caching import BasicCache
from comfy_execution.caching import CacheKeySetID
from comfy_execution.caching import CacheKeySetInputSignature
from comfy_execution.caching import HierarchicalCache
from comfy_execution.caching import LRUCache
from comfy_execution.caching import NullCache
from comfy_execution.caching import RAMPressureCache
from comfy_execution.caching import RAM_CACHE_LARGE_INTERMEDIATE
from comfy_execution.graph import DynamicPrompt
from comfy_execution.graph import ExecutionBlocker
from comfy_execution.graph import ExecutionList
from comfy_execution.graph import get_input_info
from comfy_execution.graph_types import FrozenTopologicalSort
from comfy_execution.graph_utils import GraphBuilder
from comfy_execution.graph_utils import is_link
from comfy_execution.progress import ProgressRegistry
from comfy_execution.progress import WebUIProgressHandler
from comfy_execution.progress import add_progress_handler
from comfy_execution.progress import get_progress_state
from comfy_execution.progress import reset_progress_state
from comfy_execution.utils import CurrentNodeContext
from comfy_execution.validation import LoopValidationError
from comfy_execution.validation import validate_loops
from comfy_execution.validation import validate_node_input

_module_properties = create_module_properties()
logger = logging.getLogger(__name__)

@_module_properties.getter
def _nodes():
    return get_nodes()


class IsChangedCache:
    def __init__(self, prompt_id: str, dynprompt: DynamicPrompt, outputs_cache: BasicCache):
        self.prompt_id = prompt_id
        self.dynprompt = dynprompt
        self.outputs_cache = outputs_cache
        self.is_changed = {}

    async def get(self, node_id):
        if node_id in self.is_changed:
            return self.is_changed[node_id]

        node = self.dynprompt.get_node(node_id)
        class_type = node["class_type"]
        class_def = get_nodes().NODE_CLASS_MAPPINGS[class_type]
        has_is_changed = False
        is_changed_name = None
        if issubclass(class_def, _ComfyNodeInternal) and first_real_override(class_def, "fingerprint_inputs") is not None:
            has_is_changed = True
            is_changed_name = "fingerprint_inputs"
        elif hasattr(class_def, "IS_CHANGED"):
            has_is_changed = True
            is_changed_name = "IS_CHANGED"
        if not has_is_changed:
            self.is_changed[node_id] = False
            return self.is_changed[node_id]

        if "is_changed" in node:
            self.is_changed[node_id] = node["is_changed"]
            return self.is_changed[node_id]

        # Intentionally do not use cached outputs here. We only want constants in IS_CHANGED
        input_data_all, _, v3_data = get_input_data(node["inputs"], class_def, node_id, None)
        try:
            is_changed = await _async_map_node_over_list(self.prompt_id, node_id, class_def, input_data_all, is_changed_name, v3_data=v3_data)
            is_changed = await resolve_map_node_over_list_results(is_changed)
            node["is_changed"] = [None if isinstance(x, ExecutionBlocker) else x for x in is_changed]
        except:
            node["is_changed"] = float("NaN")
        finally:
            self.is_changed[node_id] = node["is_changed"]
        return self.is_changed[node_id]


class CacheEntry(NamedTuple):
    ui: dict
    outputs: list


class CacheType(Enum):
    CLASSIC = 0
    LRU = 1
    NONE = 2
    RAM_PRESSURE = 3


class CacheSet:
    def __init__(self, cache_type=None, cache_args: Optional[CacheArgs] = None):
        if cache_args is None:
            cache_args = {}
        if cache_type == CacheType.NONE:
            self.init_null_cache()
            logger.info("Disabling intermediate node cache.")
        elif cache_type == CacheType.RAM_PRESSURE:
            cache_ram = cache_args.get("ram", 16.0)
            self.init_ram_cache(cache_ram)
            logger.info("Using RAM pressure cache.")
        elif cache_type == CacheType.LRU:
            cache_size = cache_args.get("lru", 0)
            self.init_lru_cache(cache_size)
            logger.info("Using LRU cache")
        else:
            self.init_classic_cache()

        self.all = [self.outputs, self.objects]

    # Performs like the old cache -- dump data ASAP
    def init_classic_cache(self):
        self.outputs = HierarchicalCache(CacheKeySetInputSignature, enable_providers=True)
        self.objects = HierarchicalCache(CacheKeySetID)

    def init_lru_cache(self, cache_size):
        self.outputs = LRUCache(CacheKeySetInputSignature, max_size=cache_size, enable_providers=True)
        self.objects = HierarchicalCache(CacheKeySetID)

    def init_ram_cache(self, min_headroom):
        self.outputs = RAMPressureCache(CacheKeySetInputSignature, enable_providers=True)
        self.objects = HierarchicalCache(CacheKeySetID)

    def init_null_cache(self):
        self.outputs = NullCache()
        self.objects = NullCache()

    def recursive_debug_dump(self):
        result = {
            "outputs": self.outputs.recursive_debug_dump(),
        }
        return result


def get_input_data(inputs, class_def, unique_id, execution_list=None, dynprompt=None, extra_data=None):
    if extra_data is None:
        extra_data = {}
    is_v3 = issubclass(class_def, _ComfyNodeInternal)
    v3_data: io.V3Data = {}
    hidden = None
    hidden_inputs_v3 = {}
    if hasattr(class_def, "INPUT_TYPES"):
        valid_inputs = class_def.INPUT_TYPES()
    else:
        valid_inputs = None
    if is_v3:
        valid_inputs, hidden, v3_data = _io.get_finalized_class_inputs(valid_inputs, inputs)
    input_data_all = {}
    missing_keys = {}
    for x in inputs:
        input_data = inputs[x]
        _, input_category, input_info = get_input_info(class_def, x, valid_inputs)

        def mark_missing():
            missing_keys[x] = True
            input_data_all[x] = (None,)

        if is_link(input_data) and (not input_info or not input_info.get("rawLink", False)):
            input_unique_id = input_data[0]
            output_index = input_data[1]
            if execution_list is None:
                mark_missing()
                continue  # This might be a lazily-evaluated input
            cached = execution_list.get_cache(input_unique_id, unique_id)
            if cached is None or cached.outputs is None:
                mark_missing()
                continue
            if output_index >= len(cached.outputs):
                mark_missing()
                continue
            obj = cached.outputs[output_index]
            input_data_all[x] = obj
        elif input_category is not None or (is_v3 and class_def.ACCEPT_ALL_INPUTS):
            input_data_all[x] = [input_data]

    # todo: this should be retrieved from the execution context
    if is_v3:
        if hidden is not None:
            if io.Hidden.prompt.name in hidden:
                hidden_inputs_v3[io.Hidden.prompt] = dynprompt.get_original_prompt() if dynprompt is not None else {}
            if io.Hidden.dynprompt.name in hidden:
                hidden_inputs_v3[io.Hidden.dynprompt] = dynprompt
            if io.Hidden.extra_pnginfo.name in hidden:
                hidden_inputs_v3[io.Hidden.extra_pnginfo] = extra_data.get('extra_pnginfo', None)
            if io.Hidden.unique_id.name in hidden:
                hidden_inputs_v3[io.Hidden.unique_id] = unique_id
            if io.Hidden.auth_token_comfy_org.name in hidden:
                hidden_inputs_v3[io.Hidden.auth_token_comfy_org] = extra_data.get("auth_token_comfy_org", None)
            if io.Hidden.api_key_comfy_org.name in hidden:
                hidden_inputs_v3[io.Hidden.api_key_comfy_org] = extra_data.get("api_key_comfy_org", None)
            if io.Hidden.comfy_usage_source.name in hidden:
                hidden_inputs_v3[io.Hidden.comfy_usage_source] = extra_data.get("comfy_usage_source", None)
            if io.Hidden.execution_list.name in hidden:
                hidden_inputs_v3[io.Hidden.execution_list] = execution_list
    else:
        if "hidden" in valid_inputs:
            h = valid_inputs["hidden"]
            for x in h:
                if h[x] == "PROMPT":
                    input_data_all[x] = [dynprompt.get_original_prompt() if dynprompt is not None else {}]
                if h[x] == "DYNPROMPT":
                    input_data_all[x] = [dynprompt]
                if h[x] == "EXECUTION_LIST":
                    input_data_all[x] = [execution_list]
                if h[x] == "EXTRA_PNGINFO":
                    input_data_all[x] = [extra_data.get('extra_pnginfo', None)]
                if h[x] == "UNIQUE_ID":
                    input_data_all[x] = [unique_id]
                if h[x] == "AUTH_TOKEN_COMFY_ORG":
                    input_data_all[x] = [extra_data.get("auth_token_comfy_org", None)]
                if h[x] == "API_KEY_COMFY_ORG":
                    input_data_all[x] = [extra_data.get("api_key_comfy_org", None)]
                if h[x] == "COMFY_USAGE_SOURCE":
                    input_data_all[x] = [extra_data.get("comfy_usage_source", None)]
    v3_data["hidden_inputs"] = hidden_inputs_v3
    return input_data_all, missing_keys, v3_data


def map_node_over_list(obj, input_data_all: typing.Dict[str, typing.Any], func: str, allow_interrupt=False, execution_block_cb=None, pre_execute_cb=None):
    raise ValueError("")


async def resolve_map_node_over_list_results(results):
    remaining = [x for x in results if isinstance(x, asyncio.Task) and not x.done()]
    if len(remaining) == 0:
        return [x.result() if isinstance(x, asyncio.Task) else x for x in results]
    else:
        done, pending = await asyncio.wait(remaining)
        for task in done:
            exc = task.exception()
            if exc is not None:
                raise exc
        return [x.result() if isinstance(x, asyncio.Task) else x for x in results]


@tracer.start_as_current_span("Execute Node")
async def _async_map_node_over_list(prompt_id, unique_id, obj, input_data_all, func, allow_interrupt=False, execution_block_cb=None, pre_execute_cb=None, v3_data=None, execution_list=None, executed=None):
    with context_set_execution_list_and_inputs(FrozenTopologicalSort.from_topological_sort(execution_list) if execution_list is not None else None, frozenset(executed) if executed is not None else None):
        return await __async_map_node_over_list(prompt_id=prompt_id, unique_id=unique_id, obj=obj, input_data_all=input_data_all, func=func, allow_interrupt=allow_interrupt, execution_block_cb=execution_block_cb, pre_execute_cb=pre_execute_cb, v3_data=v3_data)


async def __async_map_node_over_list(prompt_id, unique_id, obj, input_data_all, func, allow_interrupt=False, execution_block_cb=None, pre_execute_cb=None, v3_data=None):
    span = get_current_span()
    class_type = obj.__class__.__name__
    span.set_attribute("class_type", class_type)
    if input_data_all is not None:
        for kwarg_name, kwarg_value in input_data_all.items():
            if isinstance(kwarg_value, str) or isinstance(kwarg_value, bool) or isinstance(kwarg_value, int) or isinstance(kwarg_value, float):
                span.set_attribute(f"input_data_all.{kwarg_name}", kwarg_value)
            else:
                try:
                    items_to_display = []
                    if hasattr(kwarg_value, "shape"):
                        # if the object has a shape attribute (likely a NumPy array or similar), get up to the first ten elements
                        flat_values = kwarg_value.flatten() if hasattr(kwarg_value, "flatten") else kwarg_value
                        items_to_display = [flat_values[i] for i in range(min(10, flat_values.size))]
                    elif hasattr(kwarg_value, "__getitem__") and hasattr(kwarg_value, "__len__"):
                        # If the object is indexable and has a length, get the first ten items
                        items_to_display = [kwarg_value[i] for i in range(min(10, len(kwarg_value)))]

                    filtered_items = [
                        item for item in items_to_display if isinstance(item, (str, bool, int, float))
                    ]

                    if filtered_items:
                        span.set_attribute(f"input_data_all.{kwarg_name}", filtered_items)
                except TypeError:
                    pass
    # check if node wants the lists
    input_is_list = getattr(obj, "INPUT_IS_LIST", False)

    if len(input_data_all) == 0:
        max_len_input = 0
    else:
        max_len_input = max(len(x) for x in input_data_all.values())

    # get a slice of inputs, repeat last input when list isn't long enough
    def slice_dict(d, i):
        return {k: v[i if len(v) > i else -1] for k, v in d.items()}

    results = []

    async def process_inputs(inputs, index=None, input_is_list=False):
        if allow_interrupt:
            interruption.throw_exception_if_processing_interrupted()
        execution_block = None
        for k, v in inputs.items():
            if input_is_list:
                for e in v:
                    if isinstance(e, ExecutionBlocker):
                        v = e
                        break
            if isinstance(v, ExecutionBlocker):
                execution_block = execution_block_cb(v) if execution_block_cb else v
                break
        if execution_block is None:
            if pre_execute_cb is not None and index is not None:
                pre_execute_cb(index)
            # V3
            if isinstance(obj, _ComfyNodeInternal) or (is_class(obj) and issubclass(obj, _ComfyNodeInternal)):
                # if is just a class, then assign no state, just create clone
                if is_class(obj):
                    type_obj = obj
                    obj.VALIDATE_CLASS()
                    class_clone = obj.PREPARE_CLASS_CLONE(v3_data)
                # otherwise, use class instance to populate/reuse some fields
                else:
                    type_obj = type(obj)
                    type_obj.VALIDATE_CLASS()
                    class_clone = type_obj.PREPARE_CLASS_CLONE(v3_data)
                f = make_locked_method_func(type_obj, func, class_clone)
                # in case of dynamic inputs, restructure inputs to expected nested dict
                if v3_data is not None:
                    inputs = _io.build_nested_inputs(inputs, v3_data, input_is_list=input_is_list)
            # V1
            else:
                f = getattr(obj, func)
            if inspect.iscoroutinefunction(f):
                async def async_wrapper(f, prompt_id, unique_id, list_index, args):
                    # todo: this is redundant with other parts of the hiddenswitch fork, but we've shimmed it for compatibility
                    with CurrentNodeContext(prompt_id, unique_id, list_index):
                        return await f(**args)

                task = asyncio.create_task(async_wrapper(f, prompt_id, unique_id, index, args=inputs))
                # Give the task a chance to execute without yielding
                await asyncio.sleep(0)
                if task.done():
                    result = task.result()
                    results.append(result)
                else:
                    results.append(task)
            else:
                with CurrentNodeContext(prompt_id, unique_id, index):
                    result = f(**inputs)
                results.append(result)
        else:
            results.append(execution_block)

    if input_is_list:
        await process_inputs(input_data_all, 0, input_is_list=input_is_list)
    elif max_len_input == 0:
        await process_inputs({})
    else:
        for i in range(max_len_input):
            input_dict = slice_dict(input_data_all, i)
            await process_inputs(input_dict, i)
    return results


def merge_result_data(results, obj):
    # check which outputs need concatenating
    output = []
    output_is_list = [False] * len(results[0])
    if hasattr(obj, "OUTPUT_IS_LIST"):
        output_is_list = obj.OUTPUT_IS_LIST

    # merge node execution results
    for i, is_list in zip(range(len(results[0])), output_is_list):
        if is_list:
            value = []
            for o in results:
                if isinstance(o[i], ExecutionBlocker):
                    value.append(o[i])
                else:
                    value.extend(o[i])
            output.append(value)
        else:
            output.append([o[i] for o in results])
    return output


async def get_output_data(prompt_id, unique_id, obj, input_data_all, execution_block_cb=None, pre_execute_cb=None, v3_data=None, execution_list=None, executed=None):
    return_values = await _async_map_node_over_list(prompt_id, unique_id, obj, input_data_all, obj.FUNCTION, allow_interrupt=True, execution_block_cb=execution_block_cb, pre_execute_cb=pre_execute_cb, v3_data=v3_data, execution_list=execution_list, executed=executed)
    has_pending_task = any(isinstance(r, asyncio.Task) and not r.done() for r in return_values)
    if has_pending_task:
        return return_values, {}, False, has_pending_task
    output, ui, has_subgraph = get_output_from_returns(return_values, obj)
    return output, ui, has_subgraph, False


def get_output_from_returns(return_values, obj):
    results = []
    uis = []
    subgraph_results = []
    has_subgraph = False
    for i in range(len(return_values)):
        r = return_values[i]
        if isinstance(r, dict):
            if 'ui' in r:
                uis.append(r['ui'])
            if 'expand' in r:
                # Perform an expansion, but do not append results
                has_subgraph = True
                new_graph = r['expand']
                result = r.get("result", None)
                if isinstance(result, ExecutionBlocker):
                    result = tuple([result] * len(obj.RETURN_TYPES))
                subgraph_results.append((new_graph, result))
            elif 'result' in r:
                result = r.get("result", None)
                if isinstance(result, ExecutionBlocker):
                    result = tuple([result] * len(obj.RETURN_TYPES))
                results.append(result)
                subgraph_results.append((None, result))
        elif isinstance(r, _NodeOutputInternal):
            # V3
            if r.ui is not None:
                if isinstance(r.ui, dict):
                    uis.append(r.ui)
                else:
                    uis.append(r.ui.as_dict())
            if r.expand is not None:
                has_subgraph = True
                new_graph = r.expand
                result = r.result
                if r.block_execution is not None:
                    result = tuple([ExecutionBlocker(r.block_execution)] * len(obj.RETURN_TYPES))
                subgraph_results.append((new_graph, result))
            elif r.result is not None:
                result = r.result
                if r.block_execution is not None:
                    result = tuple([ExecutionBlocker(r.block_execution)] * len(obj.RETURN_TYPES))
                results.append(result)
                subgraph_results.append((None, result))
        else:
            if isinstance(r, ExecutionBlocker):
                r = tuple([r] * len(obj.RETURN_TYPES))
            results.append(r)
            subgraph_results.append((None, r))

    if has_subgraph:
        output = subgraph_results
    elif len(results) > 0:
        output = merge_result_data(results, obj)
    else:
        output = []
    ui = dict()
    # TODO: Think there's an existing bug here
    # If we're performing a subgraph expansion, we probably shouldn't be returning UI values yet.
    # They'll get cached without the completed subgraphs. It's an edge case and I'm not aware of
    # any nodes that use both subgraph expansion and custom UI outputs, but might be a problem in the future.
    if len(uis) > 0:
        ui = {k: [y for x in uis for y in x[k]] for k in uis[0].keys()}
    return output, ui, has_subgraph


def format_value(x) -> FormattedValue:
    if x is None:
        return None
    elif isinstance(x, (int, float, bool, str)):
        return x
    elif isinstance(x, dict) and not any(isinstance(v, torch.Tensor) for v in x.values()):
        return str(x)
    else:
        return str(x.__class__)


def _is_intermediate_output(dynprompt, node_id):
    class_type = dynprompt.get_node(node_id)["class_type"]
    class_def = get_nodes().NODE_CLASS_MAPPINGS[class_type]
    return getattr(class_def, 'HAS_INTERMEDIATE_OUTPUT', False)


def _should_force_output_rerun(class_def) -> bool:
    """With --force-output-rerun, an output node re-executes on a cache hit so it
    writes its files again; its inputs still come from the cache. API nodes keep
    normal caching because re-running one repeats a paid external call."""
    if not current_execution_context().configuration.force_output_rerun:
        return False
    if not getattr(class_def, "OUTPUT_NODE", False):
        return False
    return not getattr(class_def, "API_NODE", False)


def _node_meta(dynprompt, unique_id) -> dict:
    return {
        "node_id": unique_id,
        "display_node": dynprompt.get_display_node_id(unique_id),
        "parent_node": dynprompt.get_parent_node_id(unique_id),
        "real_node_id": dynprompt.get_real_node_id(unique_id),
    }


async def execute(server: ExecutorToClientProgress, dynprompt: DynamicPrompt, caches, node_id: str, extra_data: dict, executed, prompt_id, execution_list, pending_subgraph_results, pending_async_nodes, ui_outputs, asset_manager: AssetManager | None = None) -> RecursiveExecutionTuple:
    """
    Executes a prompt
    :param server:
    :param dynprompt:
    :param caches:
    :param node_id: the node id
    :param extra_data:
    :param executed:
    :param prompt_id:
    :param execution_list:
    :param pending_subgraph_results:
    :return:
    """
    if asset_manager is None:
        asset_manager = NoAssets(current_execution_context().configuration)
    with (
        context_execute_node(node_id),
        suppress_error_stack_trace(),
        vanilla_environment_node_execution_hooks(),
        use_requests_caching(),
    ):
        return await _execute(server, dynprompt, caches, node_id, extra_data, executed, prompt_id, execution_list, pending_subgraph_results, pending_async_nodes, ui_outputs, asset_manager)


async def _execute(server, dynprompt: DynamicPrompt, caches: CacheSet, current_item: str, extra_data, executed, prompt_id, execution_list: ExecutionList, pending_subgraph_results, pending_async_nodes, ui_outputs, asset_manager: AssetManager) -> RecursiveExecutionTuple:
    unique_id = current_item
    real_node_id = dynprompt.get_real_node_id(unique_id)
    display_node_id = dynprompt.get_display_node_id(unique_id)
    inputs = dynprompt.get_node(unique_id)['inputs']
    class_type = dynprompt.get_node(unique_id)['class_type']
    class_def = get_nodes().NODE_CLASS_MAPPINGS[class_type]
    cached = await caches.outputs.get(unique_id)
    # A forced output node runs once per prompt; after that its fresh result is reused.
    if cached is not None and (unique_id in executed or not _should_force_output_rerun(class_def)):
        emit_cached_output(server, unique_id, _node_meta(dynprompt, unique_id), cached, prompt_id, ui_outputs, asset_manager)
        get_progress_state().finish_progress(unique_id)
        execution_list.cache_update(unique_id, cached)
        return RecursiveExecutionTuple(ExecutionResult.SUCCESS, None, None)

    input_data_all = None
    output_ui = []
    has_subgraph = False
    try:
        if unique_id in pending_async_nodes:
            results = []
            for r in pending_async_nodes[unique_id]:
                if isinstance(r, asyncio.Task):
                    try:
                        results.append(r.result())
                    except Exception as ex:
                        # An async task failed - propagate the exception up
                        del pending_async_nodes[unique_id]
                        raise ex
                else:
                    results.append(r)
            del pending_async_nodes[unique_id]
            output_data, output_ui, has_subgraph = get_output_from_returns(results, class_def)
        elif unique_id in pending_subgraph_results:
            cached_results = pending_subgraph_results[unique_id]
            resolved_outputs = []
            for is_subgraph, result in cached_results:
                if not is_subgraph:
                    resolved_outputs.append(result)
                else:
                    resolved_output = []
                    for r in result:
                        if is_link(r):
                            source_node, source_output = r[0], r[1]
                            node_cached = execution_list.get_cache(source_node, unique_id)
                            for o in node_cached.outputs[source_output]:
                                resolved_output.append(o)

                        else:
                            resolved_output.append(r)
                    resolved_outputs.append(tuple(resolved_output))
            output_data = merge_result_data(resolved_outputs, class_def)
            output_ui = []
            del pending_subgraph_results[unique_id]
            has_subgraph = False
        else:
            get_progress_state().start_progress(unique_id)
            input_data_all, missing_keys, v3_data = get_input_data(inputs, class_def, unique_id, execution_list, dynprompt, extra_data)
            if server.client_id is not None:
                server.last_node_id = display_node_id
                server.send_sync("executing", {"node": unique_id, "display_node": display_node_id, "prompt_id": prompt_id}, server.client_id)

            obj = await caches.objects.get(unique_id)
            if obj is None:
                obj = class_def()
                await caches.objects.set(unique_id, obj)

            if issubclass(class_def, _ComfyNodeInternal):
                lazy_status_present = first_real_override(class_def, "check_lazy_status") is not None
            else:
                lazy_status_present = getattr(obj, "check_lazy_status", None) is not None
            if lazy_status_present:
                # for check_lazy_status, the returned data should include the original key of the input
                v3_data_lazy = v3_data.copy()
                v3_data_lazy["create_dynamic_tuple"] = True
                required_inputs = await _async_map_node_over_list(prompt_id, unique_id, obj, input_data_all, "check_lazy_status", allow_interrupt=True, execution_list=execution_list, executed=executed, v3_data=v3_data_lazy)
                required_inputs = await resolve_map_node_over_list_results(required_inputs)
                required_inputs = set(sum([r for r in required_inputs if isinstance(r, list)], []))
                required_inputs = [x for x in required_inputs if isinstance(x, str) and (
                        x not in input_data_all or x in missing_keys
                )]
                if len(required_inputs) > 0:
                    for i in required_inputs:
                        execution_list.make_input_strong_link(unique_id, i)
                    get_progress_state().pending_progress(unique_id)
                    return RecursiveExecutionTuple(ExecutionResult.PENDING, None, None)
                if execution_list.is_staged_node_blocked():
                    get_progress_state().pending_progress(unique_id)
                    return (ExecutionResult.PENDING, None, None)

            def execution_block_cb(block):
                if block.message is not None:
                    mes: ExecutionErrorMessage = {
                        "prompt_id": prompt_id,
                        "node_id": unique_id,
                        "node_type": class_type,
                        "executed": list(executed),

                        "exception_message": f"Execution Blocked: {block.message}",
                        "exception_type": "ExecutionBlocked",
                        "traceback": [],
                        "current_inputs": [],
                        "current_outputs": [],
                    }
                    server.send_sync("execution_error", mes, server.client_id)
                    return ExecutionBlocker(None)
                else:
                    return block

            def pre_execute_cb(call_index):
                # TODO - How to handle this with async functions without contextvars (which requires Python 3.12)?
                GraphBuilder.set_default_prefix(unique_id, call_index, 0)

            def release_node_memory():
                actions = []
                if memory_management.aimdo_enabled:
                    if logger.isEnabledFor(logging.DEBUG) and hasattr(comfy_aimdo, "control"):
                        actions.append(comfy_aimdo.control.analyze)
                    actions.extend((model_prefetch.cleanup_prefetch_queues, lambda: model_management.reset_cast_buffers(release_pins=True),
                                    comfy_aimdo.model_vbar.vbars_reset_watermark_limits))
                model_prefetch.run_cleanup(*actions, model_management.cleanup_ephemeral_models)

            with model_prefetch.cleanup_on_exit(release_node_memory):
                output_data, output_ui, has_subgraph, has_pending_tasks = await get_output_data(prompt_id, unique_id, obj, input_data_all, execution_block_cb=execution_block_cb, pre_execute_cb=pre_execute_cb, v3_data=v3_data)

            if has_pending_tasks:
                pending_async_nodes[unique_id] = output_data
                unblock = execution_list.add_external_block(unique_id)

                async def await_completion():
                    tasks = [x for x in output_data if isinstance(x, asyncio.Task)]
                    await asyncio.gather(*tasks, return_exceptions=True)
                    unblock()

                asyncio.create_task(await_completion())
                return RecursiveExecutionTuple(ExecutionResult.PENDING, None, None)
        cache_ui_value = ui_outputs.get(unique_id)
        if len(output_ui) > 0:
            asset_previews = take_asset_previews(output_ui)
            output_ui = enrich_output_with_media_metadata(output_ui)
            meta = _node_meta(dynprompt, unique_id)
            enriched_output_ui = register_executed_outputs(output_ui, prompt_id, asset_manager, asset_previews)
            ui_outputs[unique_id] = {"meta": meta, "output": enriched_output_ui}
            cache_ui_value = {"meta": meta, "output": output_ui}
            if server.client_id is not None:
                server.send_sync("executed", {"node": unique_id, "display_node": display_node_id, "output": enriched_output_ui, "prompt_id": prompt_id},
                                 server.client_id)
        if has_subgraph:
            cached_outputs = []
            new_node_ids = []
            new_output_ids = []
            new_output_links = []
            for i in range(len(output_data)):
                new_graph, node_outputs = output_data[i]
                if new_graph is None:
                    cached_outputs.append((False, node_outputs))
                else:
                    for node_id, node_info in new_graph.items():
                        new_node_ids.append(node_id)
                        display_id = node_info.get("override_display_id", unique_id)
                        dynprompt.add_ephemeral_node(node_id, node_info, unique_id, display_id)
                        # Figure out if the newly created node is an output node
                        class_type = node_info["class_type"]
                        class_def = get_nodes().NODE_CLASS_MAPPINGS[class_type]
                        if hasattr(class_def, 'OUTPUT_NODE') and class_def.OUTPUT_NODE == True:
                            new_output_ids.append(node_id)
                    for i in range(len(node_outputs)):
                        if is_link(node_outputs[i]):
                            from_node_id, from_socket = node_outputs[i][0], node_outputs[i][1]
                            new_output_links.append((from_node_id, from_socket))
                    cached_outputs.append((True, node_outputs))
            new_node_ids = set(new_node_ids)
            for cache in caches.all:
                subcache = await cache.ensure_subcache_for(unique_id, new_node_ids)
                subcache.clean_unused()
            for node_id in new_output_ids:
                execution_list.add_node(node_id)
                execution_list.cache_link(node_id, unique_id)
            for link in new_output_links:
                execution_list.add_strong_link(link[0], link[1], unique_id)
            pending_subgraph_results[unique_id] = cached_outputs
            return RecursiveExecutionTuple(ExecutionResult.PENDING, None, None)

        cache_entry = CacheEntry(ui=cache_ui_value, outputs=output_data)
        execution_list.cache_update(unique_id, cache_entry)
        await caches.outputs.set(unique_id, cache_entry)

    except interruption.InterruptProcessingException as iex:
        logger.info("Processing interrupted")

        # skip formatting inputs/outputs
        error_details: RecursiveExecutionErrorDetailsInterrupted = {
            "node_id": real_node_id,
        }

        return RecursiveExecutionTuple(ExecutionResult.FAILURE, error_details, iex)
    except Exception as ex:
        typ, _, tb = sys.exc_info()
        exception_type = full_type_name(typ)
        input_data_formatted = {}
        if input_data_all is not None:
            input_data_formatted = {}
            for name, inputs in input_data_all.items():
                input_data_formatted[name] = [format_value(x) for x in inputs]

        logger.error(format_node_exception(ex, tb, node_id=real_node_id, class_type=class_type, input_data_formatted=input_data_formatted), exc_info=False)

        if model_management.is_oom(ex):
            logger.info("Memory summary:\n%s", model_management.debug_memory_summary())
            logger.error("Got an OOM, unloading all loaded models.")
            model_management.unload_all_models()
        elif isinstance(ex, RuntimeError) and ("mat1 and mat2 shapes" in str(ex)) and "Sampler" in class_type:
            logger.info("\n\nIf you have any \"Load CLIP\" or \"*CLIP Loader\" nodes in your workflow connected to this sampler node make sure the correct file(s) and type is selected.")
        elif isinstance(ex, TypeError) and "Cannot handle this data type: (1, 1," in str(ex) and "|u1" in str(ex):
            logger.info("\n\nTIPS: This can happen when 'pixel_space' is selected in the Load VAE node. Select the VAE that matches your model instead.")

        filtered_tb = traceback.format_list(filter_traceback(tb))
        error_details: RecursiveExecutionErrorDetails = {
            "node_id": real_node_id,
            "exception_message": str(ex),
            "exception_type": exception_type,
            "traceback": filtered_tb,
            "current_inputs": input_data_formatted
        }

        if should_panic_on_exception(ex, current_execution_context().configuration.panic_when):
            logger.error(f"The exception {ex} was configured as unrecoverable, scheduling an exit")

            def sys_exit(*args):
                sys.exit(1)

            asyncio.get_event_loop().call_soon_threadsafe(sys_exit, ())

        return RecursiveExecutionTuple(ExecutionResult.FAILURE, error_details, ex)

    get_progress_state().finish_progress(unique_id)
    executed.add(unique_id)

    return RecursiveExecutionTuple(ExecutionResult.SUCCESS, None, None)


class CacheArgs(TypedDict):
    ram: NotRequired[int]
    lru: NotRequired[float]


class PromptRun:
    """State and results of one prompt execution."""
    def __init__(self, prompt_id, client_id):
        self.prompt_id = prompt_id
        self.client_id = client_id
        self.blocked = False
        self.interrupted = False
        self.last_node_id = None
        self.model_tracker = model_patcher_module.PromptModelTracker()
        self.pending_async_nodes = {} # TODO - Unify this with pending_subgraph_results
        self.status_messages = []
        self.success = True
        self.history_result = {}

    def can_progress(self):
        if not self.blocked:
            return True
        # A finished async node makes the run ready again as soon as the event loop processes it
        for results in self.pending_async_nodes.values():
            if all(r.done() for r in results if isinstance(r, asyncio.Task)):
                return True
        return False


class PromptExecutor:
    def __init__(self, server: ExecutorToClientProgress, cache_type: CacheType | Literal[False] = False, cache_args: Optional[CacheArgs] = None, asset_manager: AssetManager | None = None):
        self.status_messages = []
        self.caches: Optional[CacheSet] = None
        self.success = None
        self.cache_args = cache_args or {}
        self.cache_type = cache_type
        self.server = server
        self.asset_manager = asset_manager if asset_manager is not None else NoAssets(current_execution_context().configuration)
        self.runs = []
        self.turn_holder = None
        self.turn_changed = asyncio.Condition()
        self.raise_exceptions = False
        self.reset()
        self.history_result: HistoryResultDict | None = None

    def reset(self):
        assert not self.runs
        self.success = True
        self.caches = CacheSet(cache_type=self.cache_type, cache_args=self.cache_args)
        self.status_messages = []

    def interrupt(self, prompt_id=None):
        """Interrupt the in-flight prompt with this id, or every in-flight prompt."""
        for run in self.runs:
            if prompt_id is None or run.prompt_id == prompt_id:
                run.interrupted = True
                if run is self.turn_holder:
                    interruption.interrupt_current_processing()

    def can_start(self):
        """A new prompt may start only while every in-flight prompt is blocked on async work."""
        return self.turn_holder is None and not any(run.can_progress() for run in self.runs)

    async def wait_for_start(self):
        async with self.turn_changed:
            await self.turn_changed.wait_for(self.can_start)

    async def acquire_turn(self, run):
        # Let the loop process finished async work first so an earlier run that is ready reclaims the turn.
        await asyncio.sleep(0)
        def earlier_runs_blocked():
            # Evaluated on every wake-up: a run that finished meanwhile has left self.runs.
            return self.turn_holder is None and not any(r.can_progress() for r in self.runs[:self.runs.index(run)])
        async with self.turn_changed:
            self.turn_changed.notify_all()
            await self.turn_changed.wait_for(earlier_runs_blocked)
            self.turn_holder = run
        run.blocked = False
        interruption.interrupt_current_processing(run.interrupted)
        self.server.client_id = run.client_id
        self.server.last_prompt_id = run.prompt_id
        self.server.last_node_id = run.last_node_id

    async def release_turn(self, run, blocked=False):
        run.blocked = blocked
        run.last_node_id = self.server.last_node_id
        run.interrupted = interruption.processing_interrupted()
        if self.turn_holder is run:
            self.turn_holder = None
        async with self.turn_changed:
            self.turn_changed.notify_all()

    def add_message(self, run, event, data: dict, broadcast: bool):
        data = {
            **data,
            # todo: use a real time library
            "timestamp": int(time.time() * 1000),
        }
        run.status_messages.append((event, data))
        if run.client_id is not None or broadcast:
            self.server.send_sync(event, data, run.client_id)

    @property
    def execution_status(self) -> ExecutionStatus:
        return ExecutionStatus('success' if self.success else 'error', self.success, copy.deepcopy(self.status_messages))

    def handle_execution_error(self, run, prompt, current_outputs, executed, error, ex):
        current_span = get_current_span()
        current_span.set_status(Status(StatusCode.ERROR))
        current_span.record_exception(ex)
        try:
            encoded_prompt = json.dumps(prompt)
            current_span.set_attribute("prompt", encoded_prompt)
        except Exception as exc_info:
            pass

        node_id = error["node_id"]
        class_type = prompt[node_id]["class_type"]

        # First, send back the status to the frontend depending
        # on the exception type
        if isinstance(ex, interruption.InterruptProcessingException):
            mes: ExecutionInterruptedMessage = {
                "prompt_id": run.prompt_id,
                "node_id": node_id,
                "node_type": class_type,
                "executed": list(executed),
            }
            self.add_message(run, "execution_interrupted", mes, broadcast=True)
        else:
            mes: ExecutionErrorMessage = {
                "prompt_id": run.prompt_id,
                "node_id": node_id,
                "node_type": class_type,
                "executed": list(executed),
                "exception_message": error["exception_message"],
                "exception_type": error["exception_type"],
                "traceback": error["traceback"],
                "current_inputs": error["current_inputs"],
                "current_outputs": list(current_outputs),
            }
            self.add_message(run, "execution_error", mes, broadcast=False)

        if ex is not None and self.raise_exceptions:
            raise ex

    def execute(self, prompt, prompt_id, extra_data=None, execute_outputs=None):
        if execute_outputs is None:
            execute_outputs = []
        if extra_data is None:
            extra_data = {}
        return asyncio.run(self.execute_async(prompt, prompt_id, extra_data, execute_outputs))

    def _notify_prompt_lifecycle(self, event: str, prompt_id: str):
        if not _has_cache_providers():
            return

        for provider in _get_cache_providers():
            try:
                if event == "start":
                    provider.on_prompt_start(prompt_id)
                elif event == "end":
                    provider.on_prompt_end(prompt_id)
            except Exception as e:
                if self.raise_exceptions:
                    raise
                _cache_logger.warning(f"Cache provider {provider.__class__.__name__} error on {event}: {e}")

    async def execute_async(self, prompt, prompt_id, extra_data=None, execute_outputs=None):
        # torchao and potentially other optimization approaches break when the models are created in inference mode
        # todo: this should really be backpropagated to code which creates ModelPatchers via lazy evaluation rather than globally checked here
        if execute_outputs is None:
            execute_outputs = []
        if extra_data is None:
            extra_data = {}
        inference_mode = all(not hasattr(node_class, "INFERENCE_MODE") or node_class.INFERENCE_MODE for node_class in iterate_obj_classes(prompt))
        dynamic_prompt = DynamicPrompt(prompt)
        reset_progress_state(prompt_id, dynamic_prompt)
        extra_data_preview_method = extra_data.get("preview_method", None)
        preview_method_override = LatentPreviewMethod.from_string(extra_data_preview_method) if extra_data_preview_method is not None else None
        with context_execute_prompt(self.server, prompt_id, progress_registry=ProgressRegistry(prompt_id, dynamic_prompt, extra_data.get("client_id")), inference_mode=inference_mode, preview_method_override=preview_method_override):
            token = current_prompt_id.set(prompt_id)
            try:
                return await self._execute_async(dynamic_prompt, prompt_id, extra_data, execute_outputs, inference_mode)
            finally:
                current_prompt_id.reset(token)

    async def _execute_async(self, prompt: DynamicPrompt, prompt_id, extra_data=None, execute_outputs: list[str] = None, inference_mode: bool = True):
        if execute_outputs is None:
            execute_outputs = []
        if extra_data is None:
            extra_data = {}

        run = PromptRun(prompt_id, extra_data.get("client_id"))
        self.runs.append(run)
        ram_headroom = int(self.cache_args.get("ram", 0) * (1024 ** 3))
        ram_inactive_headroom = int(self.cache_args.get("ram_inactive", self.cache_args.get("ram", 0)) * (1024 ** 3))
        ram_release_callback = self.caches.outputs.ram_release if self.cache_type == CacheType.RAM_PRESSURE else None

        try:
            await self.acquire_turn(run)
            self.add_message(run, "execution_start", {"prompt_id": prompt_id}, broadcast=False)
            self._notify_prompt_lifecycle("start", prompt_id)
            memory_management.set_ram_cache_release_state(ram_release_callback, ram_headroom)
            with torch.inference_mode() if inference_mode else nullcontext():
                dynamic_prompt = prompt
                prompt: dict = prompt.original_prompt
                add_progress_handler(WebUIProgressHandler(self.server))
                is_changed_cache = IsChangedCache(prompt_id, dynamic_prompt, self.caches.outputs)
                for cache in self.caches.all:
                    await cache.set_prompt(dynamic_prompt, prompt.keys(), is_changed_cache)
                    cache.clean_unused()

                node_ids = list(prompt.keys())
                cache_results = await asyncio.gather(
                    *(self.caches.outputs.get(node_id) for node_id in node_ids)
                )
                executed = set()

                def force_rerun(node_id):
                    if node_id in executed:
                        return False
                    class_type = dynamic_prompt.get_node(node_id)["class_type"]
                    return _should_force_output_rerun(get_nodes().NODE_CLASS_MAPPINGS[class_type])

                # A forced output node counts as uncached while planning, so a node
                # that consumes its result waits for it to run again.
                execution_list = ExecutionList(dynamic_prompt, self.caches.outputs, run.model_tracker.add,
                                               force_rerun=force_rerun if current_execution_context().configuration.force_output_rerun else None)
                current_outputs = self.caches.outputs.all_node_ids()
                for node_id in list(execute_outputs):
                    execution_list.add_node(node_id)

                cached_nodes = [
                    node_id for node_id, result in zip(node_ids, cache_results)
                    if result is not None
                    and not (node_id in execution_list.pendingNodes and force_rerun(node_id))
                ]

                model_management.cleanup_models_gc()
                self.add_message(run, "execution_cached",
                                 {"nodes": cached_nodes, "prompt_id": prompt_id},
                                 broadcast=False)
                pending_subgraph_results = {}
                ui_node_outputs = {}

                while not execution_list.is_empty():
                    # Each node is a scheduling point: an earlier prompt that became ready goes first,
                    # and a later prompt may start while this one waits for async nodes.
                    await self.release_turn(run, blocked=execution_list.is_blocked())
                    node_id, error, ex = await execution_list.stage_node_execution()
                    node_id: str
                    await self.acquire_turn(run)
                    if error is not None:
                        run.success = False
                        self.handle_execution_error(run, dynamic_prompt.original_prompt, current_outputs, executed, error, ex)
                        break

                    assert node_id is not None, "Node ID should not be None at this point"

                    result, error, ex = await execute(self.server, dynamic_prompt, self.caches, node_id, extra_data, executed, prompt_id, execution_list, pending_subgraph_results, run.pending_async_nodes, ui_node_outputs, self.asset_manager)
                    run.success = result != ExecutionResult.FAILURE
                    if result == ExecutionResult.FAILURE:
                        self.handle_execution_error(run, dynamic_prompt.original_prompt, current_outputs, executed, error, ex)
                        break
                    elif result == ExecutionResult.PENDING:
                        execution_list.unstage_node_execution()
                    else:  # result == ExecutionResult.SUCCESS:
                        execution_list.complete_node_execution()

                    if self.cache_type == CacheType.RAM_PRESSURE:
                        ram_release_callback(ram_inactive_headroom)
                        ram_shortfall = ram_headroom - system_memory.virtual_memory_available()
                        if ram_shortfall > 0:
                            freed = ram_release_callback(ram_headroom, free_active=True, min_entry_size=RAM_CACHE_LARGE_INTERMEDIATE)
                            ram_shortfall -= freed
                        if model_management.should_free_pins_for_ram_pressure(ram_shortfall):
                            freed = model_management.free_pins(ram_shortfall + 512 * (1024 ** 2))
                            if freed < ram_shortfall:
                                if freed > 64 * (1024 ** 2):
                                    # AIMDO MEM_DECOMMIT can outrun psutil.available catching up.
                                    time.sleep(0.05)
                                ram_release_callback(ram_headroom, free_active=True)
                else:
                    # Only execute when the while-loop ends without break
                    # Send cached UI for intermediate output nodes that weren't executed
                    for node_id in dynamic_prompt.all_node_ids():
                        if node_id in executed:
                            continue
                        if not _is_intermediate_output(dynamic_prompt, node_id):
                            continue
                        cached = await self.caches.outputs.get(node_id)
                        if cached is not None:
                            emit_cached_output(self.server, node_id, _node_meta(dynamic_prompt, node_id), cached, prompt_id, ui_node_outputs, self.asset_manager)
                    self.add_message(run, "execution_success", { "prompt_id": prompt_id }, broadcast=False)

                ui_outputs = {}
                meta_outputs = {}
                for node_id, ui_info in ui_node_outputs.items():
                    ui_outputs[node_id] = ui_info["output"]
                    meta_outputs[node_id] = ui_info["meta"]
                run.history_result = {
                    "outputs": ui_outputs,
                    "meta": meta_outputs,
                }
                self.server.last_node_id = None
                if model_management.DISABLE_SMART_MEMORY:
                    model_management.unload_all_models()
        finally:
            self.runs.remove(run)
            for cache in self.caches.all:
                cache.end_prompt()
            if self.cache_type == CacheType.RAM_PRESSURE:
                detail("RAM cache evictions: prompt=%s active=%s full=%s", prompt_id, self.caches.outputs.active_evictions, self.caches.outputs.full_evictions)
            if not self.runs:
                memory_management.set_ram_cache_release_state(None, 0)
            run.model_tracker.end()
            self._notify_prompt_lifecycle("end", prompt_id)
            await self.release_turn(run)
            self.success = run.success
            self.status_messages = run.status_messages
            self.history_result = run.history_result
        return run

    @property
    def outputs_ui(self) -> dict | None:
        return self.history_result["outputs"] if self.history_result is not None else None


def iterate_obj_classes(prompt: dict[str, typing.Any]) -> typing.Generator[typing.Type[CustomNode], None, None]:
    for _, node in prompt.items():
        yield get_nodes().NODE_CLASS_MAPPINGS[node['class_type']]


def _inactive_switch_input(prompt: typing.Mapping[str, typing.Any], class_type: str, inputs: typing.Mapping[str, typing.Any]) -> str | None:
    if class_type not in {"ComfySwitchNode", "SwitchNode"}:
        return None

    switch = inputs.get("switch")
    if isinstance(switch, list) and len(switch) == 2:
        source = prompt.get(str(switch[0]))
        if source is None or source.get("class_type") != "PrimitiveBoolean" or switch[1] != 0:
            return None
        source_inputs = source.get("inputs", {})
        switch = source_inputs.get("value", source_inputs.get("widget_0"))
    if not isinstance(switch, bool):
        return None
    return "on_false" if switch else "on_true"


async def validate_inputs(prompt_id: typing.Any, prompt, item, validated: typing.Dict[str, ValidateInputsTuple], visiting: Optional[list[str]] = None) -> ValidateInputsTuple:
    # todo: this should check if LoadImage / LoadImageMask paths exist
    # todo: or, nodes should provide a way to validate their values
    if visiting is None:
        visiting = []
    unique_id = item
    if unique_id in validated:
        return validated[unique_id]

    if unique_id in visiting:
        cycle_path_nodes = visiting[visiting.index(unique_id):] + [unique_id]
        cycle_nodes = list(dict.fromkeys(cycle_path_nodes))
        cycle_path = " -> ".join(f"{node_id} ({prompt[node_id]['class_type']})" for node_id in cycle_path_nodes)
        for node_id in cycle_nodes:
            validated[node_id] = ValidateInputsTuple(False, [{
                "type": "dependency_cycle",
                "message": "Dependency cycle detected",
                "details": cycle_path,
                "extra_info": {
                    "node_id": node_id,
                    "cycle_nodes": cycle_nodes,
                }
            }], node_id)
        return validated[unique_id]

    inputs = prompt[unique_id]['inputs']
    class_type = prompt[unique_id]['class_type']
    obj_class = get_nodes().NODE_CLASS_MAPPINGS[class_type]

    error: ValidationErrorDict
    errors = []
    valid = True

    v3_data = None
    validate_function_inputs = []
    validate_has_kwargs = False
    if issubclass(obj_class, _ComfyNodeInternal):
        obj_class: _io._ComfyNodeBaseInternal
        class_inputs = obj_class.INPUT_TYPES()
        try:
            class_inputs, _, v3_data = _io.get_finalized_class_inputs(class_inputs, inputs)
        except _io.DynamicInputError as ex:
            errors.append({
                "type": "invalid_dynamic_input",
                "message": "Invalid dynamic input",
                "details": str(ex),
                "extra_info": {"input_name": ex.input_name},
            })
            validated[unique_id] = (False, errors, unique_id)
            return validated[unique_id]
        validate_function_name = "validate_inputs"
        validate_function = first_real_override(obj_class, validate_function_name)
    else:
        class_inputs = obj_class.INPUT_TYPES()
        validate_function_name = "VALIDATE_INPUTS"
        validate_function = getattr(obj_class, validate_function_name, None)

    # Custom nodes define AnyType(str) with __eq__ but no __hash__, making
    # them unhashable.  Restore str.__hash__ so downstream set/dict ops work.
    for _section in ('required', 'optional'):
        _sd = class_inputs.get(_section, {})
        if isinstance(_sd, dict):
            for _entry in _sd.values():
                if isinstance(_entry, (list, tuple)) and _entry:
                    _tv = _entry[0]
                    if isinstance(_tv, str) and type(_tv) is not str and getattr(type(_tv), '__hash__', None) is None:
                        type(_tv).__hash__ = str.__hash__

    if validate_function is not None:
        argspec = inspect.getfullargspec(validate_function)
        validate_function_inputs = argspec.args
        validate_has_kwargs = argspec.varkw is not None
    received_types = {}

    valid_inputs = set(class_inputs.get('required', {})).union(set(class_inputs.get('optional', {})))
    inactive_switch_input = _inactive_switch_input(prompt, class_type, inputs)

    for x in valid_inputs:
        if x == inactive_switch_input:
            continue
        input_type, input_category, extra_info = get_input_info(obj_class, x, class_inputs)
        assert extra_info is not None
        if x not in inputs:
            if input_category == "required":
                details = f"{x}" if not v3_data else x.split(".")[-1]
                error = {
                    "type": "required_input_missing",
                    "message": "Required input is missing",
                    "details": details,
                    "extra_info": {
                        "input_name": x
                    }
                }
                errors.append(error)
            continue

        val = inputs[x]
        info: InputTypeSpec = (input_type, extra_info)
        if isinstance(val, list):
            if len(val) != 2:
                error = {
                    "type": "bad_linked_input",
                    "message": "Bad linked input, must be a length-2 list of [node_id, slot_index]",
                    "details": f"{x}",
                    "extra_info": {
                        "input_name": x,
                        "input_config": info,
                        "received_value": val
                    }
                }
                errors.append(error)
                continue

            o_id = val[0]
            o_class_type = prompt[o_id]['class_type']
            r = get_nodes().NODE_CLASS_MAPPINGS[o_class_type].RETURN_TYPES
            received_type = r[val[1]]
            received_types[x] = received_type
            any_enum = received_type == [] and (isinstance(input_type, list) or isinstance(input_type, tuple))

            if 'input_types' not in validate_function_inputs and not validate_node_input(received_type, input_type) and not any_enum:
                details = f"{x}, {received_type} != {input_type}"
                error = {
                    "type": "return_type_mismatch",
                    "message": "Return type mismatch between linked nodes",
                    "details": details,
                    "extra_info": {
                        "input_name": x,
                        "input_config": info,
                        "received_type": received_type,
                        "linked_node": val
                    }
                }
                errors.append(error)
                continue
            try:
                visiting.append(unique_id)
                try:
                    r2 = await validate_inputs(prompt_id, prompt, o_id, validated, visiting)
                finally:
                    visiting.pop()
                if r2[0] is False:
                    # `r2` will be set in `validated[o_id]` already
                    valid = False
                    continue
            except Exception as ex:
                typ, _, tb = sys.exc_info()
                valid = False
                exception_type = full_type_name(typ)
                reasons = [{
                    "type": "exception_during_inner_validation",
                    "message": "Exception when validating inner node",
                    "details": str(ex),
                    "extra_info": {
                        "input_name": x,
                        "input_config": info,
                        "exception_message": str(ex),
                        "exception_type": exception_type,
                        "traceback": traceback.format_tb(tb),
                        "linked_node": val
                    }
                }]
                validated[o_id] = ValidateInputsTuple(False, reasons, o_id)
                continue
        else:
            try:
                # Unwraps values wrapped in __value__ key or typed wrapper.
                # This is used to pass list widget values to execution,
                # as by default list value is reserved to represent the
                # connection between nodes.
                if isinstance(val, dict):
                    if "__value__" in val:
                        val = val["__value__"]
                        inputs[x] = val

                if input_type == "INT":
                    val = int(val)
                    inputs[x] = val
                if input_type == "FLOAT":
                    val = float(val)
                    inputs[x] = val
                if input_type == "STRING":
                    val = str(val)
                    inputs[x] = val
                if input_type == "BOOLEAN":
                    val = bool(val)
                    inputs[x] = val
            except Exception as ex:
                error = {
                    "type": "invalid_input_type",
                    "message": f"Failed to convert an input value to a {input_type} value",
                    "details": f"{x}, {val}, {ex}",
                    "extra_info": {
                        "input_name": x,
                        "input_config": info,
                        "received_value": val,
                        "exception_message": str(ex)
                    }
                }
                errors.append(error)
                continue

            if x not in validate_function_inputs:
                has_min_max: IntSpecOptions | FloatSpecOptions = info[1]
                if "min" in has_min_max and val < has_min_max["min"]:
                    error = {
                        "type": "value_smaller_than_min",
                        "message": "Value {} smaller than min of {}".format(val, has_min_max["min"]),
                        "details": f"{x}",
                        "extra_info": {
                            "input_name": x,
                            "input_config": info,
                            "received_value": val,
                        }
                    }
                    errors.append(error)
                    continue
                if "max" in has_min_max and val > has_min_max["max"]:
                    error = {
                        "type": "value_bigger_than_max",
                        "message": "Value {} bigger than max of {}".format(val, has_min_max["max"]),
                        "details": f"{x}",
                        "extra_info": {
                            "input_name": x,
                            "input_config": info,
                            "received_value": val,
                        }
                    }
                    errors.append(error)
                    continue

                if isinstance(input_type, ComboOptions) or hasattr(input_type, "view_for_validation"):
                    input_type = input_type.view_for_validation()

                if isinstance(input_type, list) or input_type == io.Combo.io_type:
                    if input_type == io.Combo.io_type:
                        combo_options = extra_info.get("options", [])
                    else:
                        combo_options = input_type
                    if isinstance(val, str) and "\\" in val:
                        # try to normalize paths for comparison purposes
                        val = canonicalize_path(val)
                    if all(isinstance(item, (str, PathLike)) for item in combo_options):
                        combo_options = [canonicalize_path(item) for item in combo_options]
                    is_multiselect = extra_info.get("multiselect", False)
                    if is_multiselect and isinstance(val, list):
                        invalid_vals = [v for v in val if v not in combo_options]
                    else:
                        invalid_vals = [val] if val not in combo_options else []
                    if invalid_vals:
                        # Fallback: when a workflow value includes a subfolder prefix
                        # (e.g. "flux/flux1-dev-Q8_0.gguf") but the node's combo list
                        # only contains the basename (e.g. "flux1-dev-Q8_0.gguf"),
                        # accept the value if basename matches. This handles nodes that
                        # convert DownloadableFileList to plain list via comprehension.
                        if len(invalid_vals) == 1 and isinstance(invalid_vals[0], str) and "/" in invalid_vals[0]:
                            from os.path import basename as _basename
                            if _basename(invalid_vals[0]) in combo_options:
                                continue

                        # Fallback: model-combo inputs (lora_name, ckpt_name,
                        # unet_name, ...) accept URIs that resolve through
                        # the model_downloader at execute time — hf://,
                        # https://..., s3://..., civitai.com/models/...
                        # Let those through rather than forcing users to
                        # pre-download.
                        if len(invalid_vals) == 1 and isinstance(invalid_vals[0], str):
                            from ..component_model.uris import is_uri as _is_uri
                            if _is_uri(invalid_vals[0]) or invalid_vals[0].startswith(("https://civitai.com/", "http://civitai.com/")):
                                continue
                            # an existing file given by absolute path (--add-lora /path/x.safetensors)
                            # resolves through get_full_path_or_raise at execute time
                            if os.path.isabs(invalid_vals[0]) and os.path.isfile(invalid_vals[0]):
                                continue
                        input_config = info
                        list_info = ""

                        # Don't send back gigantic lists like if they're lots of
                        # scanned model filepaths
                        if len(combo_options) > 20:
                            list_info = f"(list of length {len(combo_options)})"
                            input_config = None
                        else:
                            list_info = str(combo_options)

                        error = {
                            "type": "value_not_in_list",
                            "message": "Value not in list",
                            "details": f"{x}: {', '.join(repr(v) for v in invalid_vals)} not in {list_info}",
                            "extra_info": {
                                "input_name": x,
                                "input_config": input_config,
                                "received_value": val,
                            }
                        }
                        errors.append(error)
                        continue

    if len(validate_function_inputs) > 0 or validate_has_kwargs:
        input_data_all, _, v3_data = get_input_data(inputs, obj_class, unique_id)
        dynamic_paths = v3_data.get("dynamic_paths", {})
        if not validate_has_kwargs:
            dynamic_paths = {key: path for key, path in dynamic_paths.items() if path.split(".")[0] in validate_function_inputs}
            v3_data = v3_data | {
                "dynamic_paths": dynamic_paths,
                "list_paths": {path for path in v3_data.get("list_paths", set()) if path.split(".")[0] in validate_function_inputs},
            }
        input_filtered = {}
        for x in input_data_all:
            input_name = dynamic_paths[x].split(".")[0] if x in dynamic_paths else x
            if input_name in validate_function_inputs or validate_has_kwargs:
                input_filtered[x] = input_data_all[x]
        if 'input_types' in validate_function_inputs:
            input_filtered['input_types'] = [received_types]

        ret = await _async_map_node_over_list(prompt_id, unique_id, obj_class, input_filtered, validate_function_name, v3_data=v3_data)
        ret = await resolve_map_node_over_list_results(ret)
        for x in input_filtered or (None,):
            for i, r in enumerate(ret):
                if r is not True and not isinstance(r, ExecutionBlocker):
                    details = x if x is not None else ""
                    if r is not False:
                        details = f"{x} - {r}" if x is not None else str(r)

                    error = {
                        "type": "custom_validation_failed",
                        "message": "Custom validation failed for node",
                        "details": details,
                        "extra_info": {"input_name": x} if x is not None else {},
                    }
                    errors.append(error)
                    continue

    ret = validated.get(unique_id, (True, [], unique_id))
    # Recursive cycle detection may have already populated an error on us. Join it.
    ret = ValidateInputsTuple(
        ret[0] and valid is True and not errors,
        ret[1] + [error for error in errors if error not in ret[1]],
        unique_id,
    )

    validated[unique_id] = ret
    return ret


def full_type_name(klass):
    module = klass.__module__
    if module == 'builtins':
        return klass.__qualname__
    return module + '.' + klass.__qualname__


@tracer.start_as_current_span("Validate Prompt")
async def validate_prompt(prompt_id: typing.Any, prompt: typing.Mapping[str, typing.Any], partial_execution_list: typing.Union[list[str], None] = None) -> ValidationTuple:
    # todo: partial_execution_list=None, because nobody uses these features
    res = await _validate_prompt(prompt_id, prompt, partial_execution_list)
    if not res.valid:
        span = get_current_span()
        span.set_status(Status(StatusCode.ERROR))
        if res.error is not None and len(res.error) > 0:
            span.set_attributes({
                f"error.{k}": v for k, v in res.error.items() if isinstance(v, (bool, str, bytes, int, float, list))
            })
            if "extra_info" in res.error and isinstance(res.error["extra_info"], dict):
                extra_info: ValidationErrorExtraInfoDict = res.error["extra_info"]
                span.set_attributes({
                    f"error.extra_info.{k}": v for k, v in extra_info.items() if isinstance(v, (str, list))
                })
        if len(res.node_errors) > 0:
            for node_id, node_error in res.node_errors.items():
                for node_error_field, node_error_value in node_error.items():
                    if isinstance(node_error_value, (str, bool, int, float)):
                        span.set_attribute(f"node_errors.{node_id}.{node_error_field}", node_error_value)
    return res


async def _validate_prompt(prompt_id: typing.Any, prompt: typing.Mapping[str, typing.Any], partial_execution_list: typing.Union[list[str], None] = None) -> ValidationTuple:
    outputs = set()
    for x in prompt:
        if 'class_type' not in prompt[x]:
            node_data = prompt[x]
            node_title = node_data.get('_meta', {}).get('title')
            error = {
                "type": "missing_node_type",
                "message": f"Node '{node_title or f'ID #{x}'}' has no class_type. The workflow may be corrupted or a custom node is missing.",
                "details": f"Node ID '#{x}'",
                "extra_info": {
                    "node_id": x,
                    "class_type": None,
                    "node_title": node_title
                }
            }
            return ValidationTuple(False, error, [], {})

        class_type = prompt[x]['class_type']
        class_ = get_nodes().NODE_CLASS_MAPPINGS.get(class_type, None)
        if class_ is None:
            node_data = prompt[x]
            node_title = node_data.get('_meta', {}).get('title', class_type)
            error = {
                "type": "missing_node_type",
                "message": f"Node '{node_title}' not found. The custom node may not be installed.",
                "details": f"Node ID '#{x}'",
                "extra_info": {
                    "node_id": x,
                    "class_type": class_type,
                    "node_title": node_title
                }
            }
            return ValidationTuple(False, error, [], {})

        if hasattr(class_, 'OUTPUT_NODE') and class_.OUTPUT_NODE is True:
            if partial_execution_list is None or x in partial_execution_list:
                outputs.add(x)

    if len(outputs) == 0:
        error = {
            "type": "prompt_no_outputs",
            "message": "Prompt has no outputs",
            "details": "",
            "extra_info": {}
        }
        return ValidationTuple(False, error, [], {})

    start_nodes = set()
    end_nodes = set()
    for node_id, node in prompt.items():
        class_def = get_nodes().NODE_CLASS_MAPPINGS[node["class_type"]]
        boundary = class_def.GET_SCHEMA().loop_boundary if issubclass(class_def, _ComfyNodeInternal) else None
        if boundary == "start":
            start_nodes.add(node_id)
        elif boundary == "end":
            end_nodes.add(node_id)

    good_outputs = set()
    errors = []
    node_errors: typing.Dict[str, NodeErrorsDictValue] = {}
    validated: typing.Dict[str, ValidateInputsTuple] = {}
    for o in outputs:
        valid = False
        reasons: List[ValidationErrorDict] = []
        try:
            m = await validate_inputs(prompt_id, prompt, o, validated)
            valid = m[0]
            reasons = m[1]
        except Exception as ex:
            typ, _, tb = sys.exc_info()
            valid = False
            exception_type = full_type_name(typ)
            reasons = [{
                "type": "exception_during_validation",
                "message": "Exception when validating node",
                "details": str(ex),
                "extra_info": {
                    "exception_type": exception_type,
                    "traceback": traceback.format_tb(tb)
                }
            }]
            validated[o] = ValidateInputsTuple(False, reasons, o)

        if valid is True:
            good_outputs.add(o)
        else:
            msgs: list[str] = [f"Failed to validate prompt for output {o}:"]
            if len(reasons) > 0:
                msgs.append("* (prompt):")
                for reason in reasons:
                    msgs.append(f"  - {reason['message']}: {reason['details']}")
            errors += [(o, reasons)]
            for node_id, result in validated.items():
                valid = result[0]
                reasons = result[1]
                # If a node upstream has errors, the nodes downstream will also
                # be reported as invalid, but there will be no errors attached.
                # So don't return those nodes as having errors in the response.
                if valid is not True and len(reasons) > 0:
                    if node_id not in node_errors:
                        class_type = prompt[node_id]['class_type']
                        node_errors[node_id] = {
                            "errors": reasons,
                            "dependent_outputs": [],
                            "class_type": class_type
                        }
                        msgs.append(f"* {class_type} {node_id}:")
                        for reason in reasons:
                            msgs.append(f"  - {reason['message']}: {reason['details']}")
                    node_errors[node_id]["dependent_outputs"].append(o)
            logger.info(' '.join(msgs))

    has_dependency_cycle = any(
        reason["type"] == "dependency_cycle"
        for valid, reasons, _ in validated.values()
        for reason in reasons
    )
    if not has_dependency_cycle:
        try:
            validate_loops(prompt, outputs, validated, start_nodes, end_nodes)
        except LoopValidationError as ex:
            dependent_outputs = ex.error["extra_info"]["output_ids"]
            for node_id in ex.error["extra_info"]["node_ids"]:
                if node_id not in node_errors:
                    node_errors[node_id] = {
                        "errors": [],
                        "dependent_outputs": [],
                        "class_type": prompt[node_id]["class_type"],
                    }
                node_errors[node_id]["errors"].append(ex.error)
                node_errors[node_id]["dependent_outputs"] = sorted(
                    set(node_errors[node_id]["dependent_outputs"]).union(dependent_outputs)
                )
            for output_id in dependent_outputs:
                good_outputs.discard(output_id)
            errors.append((dependent_outputs[0], [ex.error]))

    if len(good_outputs) == 0:
        errors_list = []
        extra_info = {}
        for o, _errors in errors:
            for error in _errors:
                errors_list.append(f"{error['message']}: {error['details']}")
                # Aggregate exception_type and traceback from validation errors
                if 'extra_info' in error and error['extra_info']:
                    if 'exception_type' in error['extra_info'] and 'exception_type' not in extra_info:
                        extra_info['exception_type'] = error['extra_info']['exception_type']
                    if 'traceback' in error['extra_info'] and 'traceback' not in extra_info:
                        extra_info['traceback'] = error['extra_info']['traceback']

        # Per OpenAPI spec, extra_info must have exception_type and traceback
        # For non-exception validation errors, provide synthetic values
        if 'exception_type' not in extra_info:
            extra_info['exception_type'] = 'ValidationError'
        if 'traceback' not in extra_info:
            # Capture current stack for validation errors that don't have their own traceback
            extra_info['traceback'] = traceback.format_stack()

        # Include detailed node_errors for actionable debugging information
        if node_errors:
            extra_info['node_errors'] = node_errors

        errors_list = "\n".join(errors_list)

        error = {
            "type": "prompt_outputs_failed_validation",
            "message": "Prompt outputs failed validation",
            "details": errors_list,
            "extra_info": extra_info
        }

        return ValidationTuple(False, error, list(good_outputs), node_errors)

    return ValidationTuple(True, None, list(good_outputs), node_errors)


class PromptQueue(AbstractPromptQueue):
    def __init__(self, server: ExecutorToClientProgress):
        self.server = server
        self.mutex = threading.RLock()
        self.not_empty = threading.Condition(self.mutex)
        self.queue: typing.List[QueueItem] = []
        self.currently_running: typing.Dict[str, QueueItem] = {}
        # history maps the second integer prompt id in the queue tuple to a dictionary with keys "prompt" and "outputs
        # todo: use the new History class for the sake of simplicity
        self.history: typing.Dict[str, HistoryEntry] = {}
        self.flags = {}

    def size(self) -> int:
        return len(self.queue)

    def put(self, item: QueueItem):
        with self.mutex:
            heapq.heappush(self.queue, item)
            self.server.queue_updated()
            self.not_empty.notify()
            self.on_change()

    def get(self, timeout=None) -> typing.Optional[typing.Tuple[QueueTuple, str]]:
        with self.not_empty:
            while len(self.queue) == 0:
                self.not_empty.wait(timeout=timeout)
                if timeout is not None and len(self.queue) == 0:
                    return None
            item_with_future: QueueItem = heapq.heappop(self.queue)
            assert item_with_future.prompt_id is not None
            assert item_with_future.prompt_id != ""
            assert item_with_future.prompt_id not in self.currently_running
            assert isinstance(item_with_future.prompt_id, str)
            task_id = item_with_future.prompt_id
            self.currently_running[task_id] = item_with_future
            self.server.queue_updated()
            return copy.deepcopy(item_with_future.queue_tuple), task_id

    def task_done(self, item_id: str, outputs: HistoryResultDict, status: Optional[ExecutionStatus], error_details: typing.Optional[ExecutionErrorMessage] = None, process_item: typing.Optional[typing.Callable[[QueueTuple], QueueItem]] = None):
        history_result = outputs
        with self.mutex:
            queue_item = self.currently_running.pop(item_id)
            prompt = queue_item.queue_tuple
            if len(self.history) > MAXIMUM_HISTORY_SIZE:
                self.history.pop(next(iter(self.history)))

            status_dict = None
            if status is not None:
                status_dict: Optional[ExecutionStatusAsDict] = status.as_dict(error_details=None)

            outputs_ = history_result["outputs"]
            if process_item is not None:
                prompt = process_item(prompt)

            history_entry: HistoryEntry = {
                "prompt": public_queue_tuple(prompt.queue_tuple if isinstance(prompt, QueueItem) else prompt),
                **copy.deepcopy(history_result),
                "output_revision": uuid.uuid4().hex,
            }
            if status_dict is not None:
                history_entry["status"] = status_dict
            self.history[prompt[1]] = history_entry
            self.server.queue_updated()
            if queue_item.completed:
                queue_item.completed.set_result(outputs_)
            self.on_change()

    # Note: slow
    def get_current_queue(self) -> AbstractPromptQueueGetCurrentQueueItems:
        with self.mutex:
            out: typing.List[QueueItem] = []
            for x in self.currently_running.values():
                out += [x]
            return out, copy.deepcopy(self.queue)

    # read-safe as long as queue items are immutable
    def get_current_queue_volatile(self) -> AbstractPromptQueueGetCurrentQueueItems:
        with self.mutex:
            running = [x for x in self.currently_running.values()]
            queued = copy.copy(self.queue)
            return running, queued

    def interrupt_if_running(self, prompt_id):
        """Interrupt the running prompt with this id, atomically.

        Checks the live running set and signals the interrupt under the queue
        mutex, so the worker cannot move the job to done in between. Returns
        True if a matching job was running and an interrupt was signalled,
        False otherwise.
        """
        with self.mutex:
            for item in self.currently_running.values():
                if item.prompt_id == prompt_id:
                    self.interrupt_prompt(prompt_id)
                    return True
        return False

    def get_tasks_remaining(self):
        with self.mutex:
            return len(self.queue) + len(self.currently_running)

    def wipe_queue(self):
        with self.mutex:
            for item in self.queue:
                if item.completed:
                    item.completed.set_exception(Exception("queue cancelled"))
            self.queue = []
            self.server.queue_updated()

    def delete_queue_item(self, function):
        with self.mutex:
            for x in range(len(self.queue)):
                if function(self.queue[x].queue_tuple):
                    if len(self.queue) == 1:
                        self.wipe_queue()
                    else:
                        item = self.queue.pop(x)
                        if item.completed:
                            item.completed.set_exception(Exception("queue item deleted"))
                        heapq.heapify(self.queue)
                    self.server.queue_updated()
                    return True
        return False

    def get_job_list_snapshot(self, include_history):
        with self.mutex:
            return (*self.get_current_queue_volatile(), self.history.copy() if include_history else {})

    def get_job_outputs_snapshot(self, prompt_id):
        """Read a job's published outputs and their revision under the queue lock."""
        with self.mutex:
            if prompt_id in self.currently_running:
                return {}, None
            if any(item.prompt_id == prompt_id for item in self.queue):
                return {}, None
            item = self.history.get(prompt_id)
            if item is not None:
                return item.get('outputs', {}), item.get('output_revision')
            return None

    def get_history(self, prompt_id=None, max_items=None, offset=-1, map_function=None):
        with self.mutex:
            if prompt_id is None:
                out = {}
                i = 0
                if offset < 0 and max_items is not None:
                    offset = len(self.history) - max_items
                for k in self.history:
                    if i >= offset:
                        p = self.history[k]
                        if map_function is not None:
                            p = map_function(p)
                        out[k] = p
                        if max_items is not None and len(out) >= max_items:
                            break
                    i += 1
                return out
            elif prompt_id in self.history:
                p = self.history[prompt_id]
                if map_function is None:
                    p = copy.deepcopy(p)
                else:
                    p = map_function(p)
                return {prompt_id: p}
            else:
                return {}

    def wipe_history(self):
        with self.mutex:
            self.history.clear()

    def delete_history_item(self, id_to_delete: str):
        with self.mutex:
            self.history.pop(id_to_delete, None)

    def set_flag(self, name, data):
        with self.mutex:
            self.flags[name] = data
            self.not_empty.notify()
            self.on_change()

    def get_flags(self, reset=True):
        with self.mutex:
            if reset:
                ret = self.flags
                self.flags = {}
                return ret
            else:
                return self.flags.copy()
