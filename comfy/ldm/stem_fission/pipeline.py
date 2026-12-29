# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the same directory.

"""Separation of whole songs."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor

from ... import audio as dsp
from ... import memory_management, model_management, storage, utils
from ...model_patcher import get_model_patcher_class
from .encoder import AudioEncoder
from .models import MODELS
from .separator import CHANNELS, SAMPLE_RATE, Separator

CHUNK_LENGTH = 8 * SAMPLE_RATE

# Refinement passes per chunk and number of chunks that cover each sample.
QUALITY = {"medium": (1, 2), "high": (3, 2), "highest": (3, 4)}


class StemSeparator:
    """Separates songs of any length into stems.

    A song is cut into overlapping 8-second chunks that are separated one at a time
    and cross-faded back together.

    Attributes:
        stems: Names of the stems returned by :meth:`separate`.
        passes: Refinement passes per chunk. Only v1-Large refines its estimates.
        overlap: Number of chunks that cover each sample.
    """

    def __init__(
        self,
        encoder: AudioEncoder,
        separators: dict[tuple[str, ...], Separator],
        stems: Iterable[str],
        *,
        residual: str | None = None,
        extend_edges: bool = True,
        passes: int = 1,
        overlap: int = 2,
    ) -> None:
        self.encoder = encoder
        self.separators = separators
        self.stems = tuple(stems)
        self.residual = residual
        self.extend_edges = extend_edges
        self.passes = passes
        self.overlap = overlap
        self.patchers = []

    @classmethod
    def load(cls, path, target="all", quality="default"):
        state, metadata = utils.load_torch_file(path, safe_load=True, return_metadata=True)
        spec = MODELS.get((metadata or {}).get("stem_fission"))
        if spec is None:
            raise ValueError("Expected a converted Stem Fission checkpoint")
        stems = spec.stems if target == "all" else (target,)
        if not set(stems).issubset(spec.stems):
            raise ValueError(f"Unsupported target {target}. Available stems: {spec.stems}")
        passes, overlap = QUALITY[spec.default_quality if quality == "default" else quality]
        device = model_management.get_torch_device()
        dtype = torch.bfloat16 if model_management.should_use_bf16(device) else torch.float32
        patchers = []

        def component(module, config, prefix):
            with torch.device("meta"):
                network = module(config)
            weights = {k.removeprefix(prefix): v.to(dtype) for k, v in state.items() if k.startswith(prefix)}
            network.load_state_dict(weights, strict=True, assign=True)
            memory_management.record_file_backing(network, weights)
            network.eval().requires_grad_(False)
            patcher = get_model_patcher_class()(
                network,
                load_device=device,
                offload_device=model_management.unet_offload_device(),
                fast_disk=storage.state_dict_fast_disk(weights),
            )
            model_management.archive_model_dtypes(network)
            patchers.append(patcher)
            return network

        encoder = component(AudioEncoder, spec.encoder, "encoder.")
        separators = {
            names: component(Separator, spec.separator, f"separator.{names[0]}.")
            for names in spec.separator_weights
            if spec.residual in stems or not set(names).isdisjoint(stems)
        }
        result = cls(
            encoder,
            separators,
            stems,
            residual=spec.residual,
            extend_edges=spec.extend_edges,
            passes=passes,
            overlap=overlap,
        )
        result.patchers = patchers
        return result

    @property
    def device(self) -> torch.device:
        return self.patchers[0].load_device

    @torch.inference_mode()
    def separate(self, waveform: Tensor, sample_rate: int) -> dict[str, Tensor]:
        """Separates ``waveform`` [channels, samples] into stereo stems of the same length and sample rate.

        Mono input is treated as stereo with two equal channels.
        """
        if waveform.ndim != 2 or waveform.shape[0] not in (1, CHANNELS) or waveform.shape[1] == 0:
            raise ValueError(f"expected a mono or stereo waveform [channels, samples], got {list(waveform.shape)}")
        # The fixed eight-second window needs workspace even when previous song models remain cached.
        model_management.load_models_gpu(self.patchers, memory_required=4 * 1024**3)
        waveform = waveform.to("cpu", torch.float32).expand(CHANNELS, -1)
        estimates = self._separate_song(self._resample(waveform, sample_rate, SAMPLE_RATE))
        stems = {}
        for stem, estimate in estimates.items():
            estimate = self._resample(estimate, SAMPLE_RATE, sample_rate)
            stems[stem] = F.pad(estimate, (0, waveform.shape[1] - estimate.shape[1]))  # pads or trims
        if self.residual in self.stems:
            stems[self.residual] = waveform - sum(stems.values())
        return {stem: stems[stem] for stem in self.stems}

    def _resample(self, waveform: Tensor, source_rate: int, target_rate: int) -> Tensor:
        if source_rate == target_rate:
            return waveform
        return dsp.resample(
            waveform.to(self.device),
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        ).cpu()

    def _separate_song(self, mixture: Tensor) -> dict[str, Tensor]:
        """Separates ``mixture`` [channels, samples] at ``SAMPLE_RATE`` into stems of the same shape."""
        samples = mixture.shape[-1]
        hop = CHUNK_LENGTH // self.overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if self.extend_edges and samples > 2 * margin else 0
        if self.extend_edges:
            starts = [*range(0, padding + samples, hop)]  # chunks that start after the song hold only padding
        else:
            last = max(0, samples - CHUNK_LENGTH)
            starts = [*range(0, last, hop), last]
        mixture = F.pad(mixture, (padding, padding), mode="reflect")

        names = [stem for stems in self.separators for stem in stems]
        total = torch.zeros(len(names), *mixture.shape)
        weight = torch.zeros(mixture.shape[-1])
        progress = utils.ProgressBar(len(starts))
        for start in starts:
            model_management.throw_exception_if_processing_interrupted()
            end = min(start + CHUNK_LENGTH, mixture.shape[-1])
            window = self._window(end - start, first=start == 0, last=end == mixture.shape[-1])
            estimates = window * self._separate_chunk(mixture[:, start:end].to(self.device))
            total[..., start:end] += estimates.cpu()
            weight[start:end] += window.cpu()
            progress.update(1)
        return dict(zip(names, (total / weight)[..., padding : padding + samples]))

    def _window(self, length: int, first: bool, last: bool) -> Tensor:
        """Weights of a chunk, which fades in and out except at the ends of the song."""
        fade = CHUNK_LENGTH // 10 if self.overlap > 1 else 0
        window = torch.ones(length, device=self.device)
        if not first:
            window[:fade] = torch.linspace(0, 1, fade, device=self.device)[:length]
        if not last:
            window[length - fade :] = torch.linspace(1, 0, fade, device=self.device)
        return window

    def _separate_chunk(self, chunk: Tensor) -> Tensor:
        """Separates ``chunk`` [channels, samples] into [stems, channels, samples]."""
        samples = chunk.shape[-1]
        chunk = chunk.unsqueeze(0)
        features = self.encoder(chunk)
        mode = "reflect" if self.extend_edges and samples > CHUNK_LENGTH // 2 else "constant"
        chunk = F.pad(chunk, (0, CHUNK_LENGTH - samples), mode=mode)
        estimates = [separator(chunk, features, self.passes) for separator in self.separators.values()]
        return torch.cat(estimates, dim=1)[0, ..., :samples]
