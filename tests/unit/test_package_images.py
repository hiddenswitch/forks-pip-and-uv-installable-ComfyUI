import sys

import pytest
import torch
from PIL import Image

from comfy.cmd import folder_paths
from comfy.nodes.base_nodes import LoadImage, LoadImageMask
from comfy_extras.nodes.nodes_open_api import LoadImageFromURL


@pytest.fixture
def package_image(tmp_path, monkeypatch):
    package = tmp_path / "workflow_images"
    assets = package / "icons"
    assets.mkdir(parents=True)
    (package / "__init__.py").write_text("raise AssertionError('package code ran')")
    (assets / "__init__.py").touch()
    image = assets / "Green pixel.PNG"
    Image.new("RGB", (8, 6), "lime").save(image)
    monkeypatch.syspath_prepend(str(tmp_path))
    return image


def test_load_packaged_image_without_importing_the_package(package_image):
    uri = f"pkg://workflow_images.icons/{package_image.name}"
    assert LoadImage.VALIDATE_INPUTS(uri) is True
    original = LoadImage.IS_CHANGED(uri)
    for pixels, mask in [LoadImage().load_image(uri), LoadImageFromURL().execute(value=uri)]:
        assert pixels.shape == (1, 6, 8, 3)
        torch.testing.assert_close(pixels[0, 0, 0], pixels.new_tensor([0., 1., 0.]))
        assert not mask.any()
    green, = LoadImageMask().load_image_mask(uri, "green")
    assert green.all()
    Image.new("RGB", (8, 6), "blue").save(package_image)
    assert LoadImage.IS_CHANGED(uri) != original
    assert folder_paths.get_image_filepath(f"pkg://workflow_images/icons/{package_image.name}") == str(package_image.resolve())
    assert "workflow_images" not in sys.modules
    assert not folder_paths.exists_annotated_filepath(uri)
    with pytest.raises(ValueError):
        folder_paths.get_annotated_filepath(uri)


@pytest.mark.parametrize("uri", [
    "pkg://workflow_images/icons/missing.png",
    "pkg://workflow_images/icons/__init__.py",
    "pkg://workflow_images.icons/../icons/Green pixel.PNG",
    "pkg://workflow_images.icons//Green pixel.PNG",
    "pkg://workflow_images..icons/Green pixel.PNG",
    "pkg://workflow_images/icons/*.PNG",
    "pkg://workflow_images/icons/Green pixel.PNG::file://x",
    "pkg://workflow_images/icons/Green pixel.PNG?x",
    "pkg://workflow_images/icons%2fGreen pixel.PNG",
    r"pkg://workflow_images/icons\Green pixel.PNG",
    "pkg://workflow_images/C:/Green pixel.PNG",
    "pkg://unknown_image_package/picture.png",
])
def test_invalid_package_image_is_rejected_at_validation_and_load(package_image, uri):
    assert LoadImage.VALIDATE_INPUTS(uri) is not True
    with pytest.raises(ValueError):
        LoadImage().load_image(uri)
    with pytest.raises(ValueError):
        LoadImageFromURL().execute(value=uri)


def test_packaged_image_cannot_escape_through_a_symlink(package_image, tmp_path):
    outside = tmp_path / "outside.png"
    outside.write_bytes(package_image.read_bytes())
    try:
        (package_image.parent / "link.png").symlink_to(outside)
    except OSError:
        pytest.skip("symlinks unavailable")
    uri = "pkg://workflow_images.icons/link.png"
    assert LoadImage.VALIDATE_INPUTS(uri) is not True
    with pytest.raises(ValueError):
        LoadImageFromURL().execute(value=uri)


@pytest.mark.parametrize("mode", ["P", "RGBA"])
def test_packaged_image_transparency(package_image, mode):
    frame = Image.new(mode, (8, 6))
    if mode == "P":
        frame.info["transparency"] = 0
        frame.putpixel((0, 0), 1)
    else:
        frame.putpixel((0, 0), (0, 255, 0, 255))
    frame.save(package_image)
    uri = f"pkg://workflow_images.icons/{package_image.name}"
    pixels, mask = LoadImageFromURL().execute(value=uri, alpha_is_transparency=True)
    assert pixels.shape == (1, 6, 8, 4)
    assert mask[0, 0, 0] == 0
    assert mask[0, 0, 1] == 1
    torch.testing.assert_close(mask, 1 - pixels[..., 3])
