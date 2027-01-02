import pytest
import torch

from comfy_extras.nodes.nodes_images import ImageCropToMask, ImageMergeTileList, SplitImageToTileList
from comfy_extras.nodes.nodes_mask import (
    CropMask, FeatherMask, GrowMask, ImageCompositeMasked, MaskComposite, ThresholdMask,
)
from comfy_extras.nodes.nodes_post_processing import ResizeImageMaskNode, ResizeType


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    return torch.device(request.param)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("overlap", [0, 16, 52])
def test_overlapping_tiles_reconstruct_every_pixel(device, dtype, overlap):
    # Neither dimension fits a whole number of tiles. Nonzero corners reveal lost edge weights.
    image = torch.rand(2, 89, 145, 4, generator=torch.Generator().manual_seed(5)).to(device, dtype)
    image[:, 0, 0] = 1
    tiles, = SplitImageToTileList.execute(image, 80, 64, overlap).result
    torch.testing.assert_close(tiles[0], image[:, :64, :80])
    torch.testing.assert_close(tiles[-1], image[:, -64:, -80:])
    actual, = ImageMergeTileList.execute(tiles, [145], [89], [overlap]).result
    torch.testing.assert_close(actual, image)


def test_tile_seam_blends_edited_tiles(device):
    left = torch.zeros(1, 64, 64, 3, device=device)
    out, = ImageMergeTileList.execute([left, 1 - left], [112], [64], [16]).result
    assert not out[:, :, :48].any()
    torch.testing.assert_close(out[:, :, 64:], torch.ones_like(out[:, :, 64:]))
    seam = out[0, 32, 48:64, 0]
    assert (seam.diff() > 0).all()
    torch.testing.assert_close(seam + seam.flip(0), torch.ones_like(seam))


@pytest.mark.parametrize("inverted", [False, True])
def test_crop_to_mask_keeps_entire_subject_and_broadcasts_mask(inverted):
    images = torch.zeros(2, 64, 64, 4)
    images[0, 16:48, 16:48, 0] = 1
    images[1, 16:48, 16:48, 1] = 1
    mask = images[:1, :, :, 0]
    rgb, alpha = ImageCropToMask.execute(images, 1 - mask if inverted else mask, 64, 64, 1, 0, "#0000ff").result
    expected = torch.eye(3)[:2, None, None].expand(2, 64, 64, 3)
    torch.testing.assert_close(rgb.cpu().float(), expected)
    torch.testing.assert_close(alpha.cpu(), torch.ones(2, 64, 64))


@pytest.mark.parametrize("grow", [-1, 1])
def test_padded_crop_fills_outside_with_background(grow):
    mask = torch.zeros(1, 16, 16)
    mask[:, :8, :4] = 1
    images = torch.ones(1, 32, 32, 3)
    rgb, alpha = ImageCropToMask.execute(images, mask, 64, 64, 2, grow, "#ff0000").result
    assert alpha[0, 32, 32].item() == pytest.approx(1, abs=1e-5)
    assert alpha[0, 0, 0] == 0
    torch.testing.assert_close(rgb[0, 0, 0].cpu().float(), torch.tensor([1., 0., 0.]))
    torch.testing.assert_close(rgb[..., 1].float(), alpha.float(), atol=1 / 255, rtol=0)


def test_crop_rejects_unpaired_masks():
    with pytest.raises(ValueError, match="Mask batch"):
        ImageCropToMask.execute(torch.zeros(2, 64, 64, 3), torch.zeros(3, 64, 64), 64, 64, 1, 0, "#000000")


@pytest.mark.parametrize("operation,expected", [
    ("multiply", [0.1875, 0.5625]), ("add", [1., 1.]), ("subtract", [0.5, 0.]),
    ("and", [0., 1.]), ("or", [1., 1.]), ("xor", [1., 0.]),
])
def test_mask_operations_clip_to_destination(device, operation, expected):
    dst = torch.full((2, 3, 4), 0.75, device=device)
    src = torch.tensor([[[0.25, 0.75, 1.], [1., 1., 1.]]], device=device)
    result, = MaskComposite.execute(dst, src, 2, 2, operation).result
    target = torch.full_like(dst, 0.75)
    target[:, 2, 2:] = torch.tensor(expected, device=device)
    torch.testing.assert_close(result, target)
    assert (dst == 0.75).all()


@pytest.mark.parametrize("x,y", [(5, 0), (0, 5)])
def test_mask_entirely_outside_canvas_is_ignored(x, y):
    dst = torch.ones(1, 4, 4)
    out, = MaskComposite.execute(dst, torch.ones(1, 3, 3), x, y, "subtract").result
    torch.testing.assert_close(out, torch.ones_like(dst))


@pytest.mark.parametrize("tapered", [True, False])
def test_mask_growth_and_erosion(device, tapered):
    mask = torch.zeros(2, 5, 5, device=device)
    mask[0, 2, 2] = 1
    grown, = GrowMask.execute(mask, 1, tapered).result
    expected = torch.zeros_like(mask)
    expected[0, 1:4, 1:4] = 1
    if tapered:
        expected[0, 1:4:2, 1:4:2] = 0
    torch.testing.assert_close(grown, expected)
    restored, = GrowMask.execute(grown, -1, tapered).result
    torch.testing.assert_close(restored, mask)


def test_masked_paste_and_threshold(device):
    dst = torch.zeros(2, 5, 6, 3, device=device)
    src = torch.ones(1, 4, 4, 3, device=device)
    mask, = FeatherMask.execute(torch.ones(1, 4, 4, device=device), 2, 2, 2, 2).result
    out, = ImageCompositeMasked.execute(dst, src, 4, 3, False, mask).result
    patch = torch.tensor([[0.25, 0.5], [0.5, 1.]], device=device)
    expected = torch.zeros_like(dst)
    expected[:, 3:, 4:, :] = patch[..., None]
    torch.testing.assert_close(out, expected)
    assert not dst.any()
    cropped, = CropMask.execute(mask, 0, 0, 2, 2).result
    binary, = ThresholdMask.execute(cropped, 0.5).result
    torch.testing.assert_close(binary, (patch > 0.5).float()[None])
    filled, = ImageCompositeMasked.execute(dst, src, 0, 0, True).result
    torch.testing.assert_close(filled, torch.ones_like(dst))


@pytest.mark.parametrize("kind,options", [
    (ResizeType.SCALE_DIMENSIONS, dict(width=128, height=64, crop="disabled")),
    (ResizeType.SCALE_WIDTH, dict(width=128)),
    (ResizeType.SCALE_HEIGHT, dict(height=64)),
    (ResizeType.SCALE_LONGER_DIMENSION, dict(longer_size=128)),
    (ResizeType.SCALE_SHORTER_DIMENSION, dict(shorter_size=64)),
    (ResizeType.SCALE_BY, dict(multiplier=2)),
    (ResizeType.MATCH_SIZE, dict(match=torch.empty(1, 64, 128), crop="disabled")),
])
def test_image_and_mask_resize_keep_pixels_aligned(device, kind, options):
    mask = torch.rand(2, 32, 64, device=device)
    image = torch.stack((mask, 1 - mask, mask), dim=-1)
    settings = {"resize_type": kind, **options}
    scaled_mask, = ResizeImageMaskNode.execute(mask, "nearest-exact", settings).result
    scaled_image, = ResizeImageMaskNode.execute(image, "nearest-exact", settings).result
    expected = mask.repeat_interleave(2, 1).repeat_interleave(2, 2)
    torch.testing.assert_close(scaled_mask, expected)
    torch.testing.assert_close(scaled_image, torch.stack((expected, 1 - expected, expected), dim=-1))


@pytest.mark.parametrize("portrait", [False, True])
def test_resize_to_multiple_crops_center_or_stretches(portrait):
    mask = torch.arange(70).float()[None, None, :].expand(1, 32, -1) / 69
    if portrait:
        mask = mask.transpose(1, 2)
    axis = 1 if portrait else 2
    settings = {"resize_type": ResizeType.SCALE_TO_MULTIPLE, "multiple": 8}
    cropped, = ResizeImageMaskNode.execute(mask, "nearest-exact", settings).result
    torch.testing.assert_close(cropped, mask.narrow(axis, 3, 64))
    settings["resize_type"] = ResizeType.STRETCH_TO_MULTIPLE
    stretched, = ResizeImageMaskNode.execute(mask, "nearest-exact", settings).result
    assert stretched.shape == cropped.shape
    torch.testing.assert_close(stretched.select(axis, 0), mask.select(axis, 0))
    torch.testing.assert_close(stretched.select(axis, -1), mask.select(axis, -1))


@pytest.mark.parametrize("kind,options,shape", [
    (ResizeType.SCALE_LONGER_DIMENSION, dict(longer_size=16), (1, 1, 16)),
    (ResizeType.SCALE_BY, dict(multiplier=0.125), (1, 1, 16)),
])
def test_resize_keeps_thin_masks_nonempty(kind, options, shape):
    mask = torch.ones(1, 1, 128)
    out, = ResizeImageMaskNode.execute(mask, "bilinear", {"resize_type": kind, **options}).result
    torch.testing.assert_close(out, torch.ones(shape))


def test_crop_to_mask_downsamples_thin_input():
    image = torch.ones(1, 1, 256, 3)
    rgb, mask = ImageCropToMask.execute(image, image[..., 0], 64, 64, 1, 0, "#000000").result
    assert mask.max() > 0.9
    torch.testing.assert_close(rgb[..., 0].float(), mask.float(), atol=1 / 255, rtol=0)


@pytest.mark.parametrize("kind,params", [
    (ResizeType.SCALE_LONGER_DIMENSION, dict(longer_size=256)),
    (ResizeType.SCALE_SHORTER_DIMENSION, dict(shorter_size=128)),
    (ResizeType.SCALE_TOTAL_PIXELS, dict(megapixels=0.03125)),
])
def test_resize_portrait_to_same_area(kind, params):
    mask = torch.arange(128).float()[None, :, None].expand(1, -1, 64) / 128
    out, = ResizeImageMaskNode.execute(mask, "nearest-exact", {"resize_type": kind, **params}).result
    torch.testing.assert_close(out, mask.repeat_interleave(2, 1).repeat_interleave(2, 2))
