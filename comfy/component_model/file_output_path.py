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
    filename, output_dir = folder_paths.annotated_filepath(str(filename))

    if output_dir is None:
        output_dir = folder_paths.get_directory_by_type(type)
    if output_dir is None:
        raise ValueError(f"no such output directory because invalid type specified (type={type})")
    # seems to misbehave
    subfolder = (subfolder or "").replace("\\", "/")
    path = os.path.abspath(os.path.join(output_dir, subfolder, filename))
    if not folder_paths.is_within_directory(output_dir, path):
        raise PermissionError(f"{path} is not a subpath of {output_dir}")
    return str(Path(path).resolve(strict=True))
