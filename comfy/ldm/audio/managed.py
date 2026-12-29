from ... import model_management as mm
from ... import memory_management, storage
from ...model_patcher import get_model_patcher_class


def managed(module, state):
    module.load_state_dict(state, strict=True, assign=True)
    memory_management.record_file_backing(module, state)
    module.eval().requires_grad_(False)
    patcher = get_model_patcher_class()(
        module,
        load_device=mm.get_torch_device(),
        offload_device=mm.unet_offload_device(),
        fast_disk=storage.state_dict_fast_disk(state),
    )
    mm.archive_model_dtypes(module)
    return patcher
