"""Build a verified audio model in a private directory before exposing it to loaders."""

from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory

from ...model_downloader_types import ConvertedFile, HuggingFile


def prepare(model: ConvertedFile, folder: Path, fetch):
    target = folder / model.filename
    folder.mkdir(parents=True, exist_ok=True)
    convert = import_module(".convert_" + model.converter, __package__).convert
    with TemporaryDirectory(dir=folder) as scratch:
        base = Path(scratch)
        sources = []
        for item in model.sources:
            root = base / (item.repo_id if isinstance(item, HuggingFile) else "assets")
            path = root / item.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            fetch(item, root)
            if isinstance(item, HuggingFile) and path.stat().st_size != item.size:
                raise ValueError(f"Unexpected size for {item.repo_id}/{item.filename}")
            sources.append(path)
        name = target.stem
        source = sources[0].parent
        if model.converter == "stem_fission":
            t5 = sources[1].parent if name.startswith("sam-audio-") else None
            convert(source, name.removeprefix("stem-fission-"), base, t5)
        elif name == "heartmula_3b_hny":
            convert(source, base, tokenizer=sources[-1])
        elif name == "mulacover":
            convert(source, base, style=sources[-1].parent)
        elif name == "soulx_svs":
            convert(source, None, base, phones=sources[1])
        elif name == "soulx_svc":
            convert(source, sources[1], base)
        elif model.converter == "singer_transfer":
            convert(name, *sources, base)
        elif name == "sonicmaster":
            convert(*sources, base)
        elif name in ("basic_pitch", "rmvpe"):
            convert(sources[0], base)
        elif name in ("rosvot", "magenta_rt3", "moss_sfx_v2"):
            convert(source.parent, base)
        else:
            convert(source, base)
        if not target.exists():
            (base / model.filename).replace(target)
    return str(target)
