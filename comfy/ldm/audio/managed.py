from ... import model_management as mm
from ...model_patcher import get_model_patcher_class


def managed(module, state):
    module.load_state_dict(state, strict=True, assign=True)
    module.eval().requires_grad_(False)
    patcher = get_model_patcher_class()(
        module, load_device=mm.get_torch_device(), offload_device=mm.unet_offload_device()
    )
    mm.archive_model_dtypes(module)
    return patcher
