import os
from pathlib import Path
from typing import Literal, Optional

from ..cmd import folder_paths


def file_output_path(filename: str, type: Literal["input", "output", "temp"] = "output",
                     subfolder: Optional[str] = None) -> str:
    """
    Takes the contents of a file output node and returns an actual path to the file referenced in it.

    This is adapted from the /view code
    :param filename:
    :param type:
    :param subfolder:
    :raises FileNotFoundError: if the path does not have a file
    :raises PermissionError: if the path is outside the directory for its type
    :return:
    """
    raw_filename = str(filename)
    raw_subfolder = subfolder or ""
    if "\x00" in raw_filename or "\x00" in raw_subfolder:
        raise PermissionError("null bytes are not allowed in file output paths")

    filename, output_dir = folder_paths.annotated_filepath(raw_filename.replace("\\", "/"))

    if output_dir is None:
        output_dir = folder_paths.get_directory_by_type(type)
    if output_dir is None:
        raise ValueError(f"no such output directory because invalid type specified (type={type})")

    normalized_subfolder = raw_subfolder.replace("\\", "/")
    normalized_filename = filename.replace("\\", "/")
    if os.path.isabs(normalized_filename) or os.path.isabs(normalized_subfolder):
        raise PermissionError(f"{filename} is not a relative subpath of {output_dir}")

    root = Path(output_dir).resolve()
    candidate = root / normalized_subfolder / normalized_filename if normalized_subfolder else root / normalized_filename
    lexical_resolved = candidate.resolve(strict=False)
    if not lexical_resolved.is_relative_to(root):
        raise PermissionError(f"{lexical_resolved} is not a subpath of {root}")
    strict_resolved = candidate.resolve(strict=True)
    if not strict_resolved.is_relative_to(root):
        raise PermissionError(f"{strict_resolved} is not a subpath of {root}")
    return str(strict_resolved)
