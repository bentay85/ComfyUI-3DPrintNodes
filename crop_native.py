import torch

import comfy.model_management
import comfy.utils
from comfy_api.latest import IO
from comfy_extras.nodes_images import _crop_image_with_mask


class CropImageToMaskNative(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="CropImageToMaskNative",
            display_name="Crop Image to Mask (Native Size)",
            search_aliases=["crop to mask", "mask crop", "native crop", "pixal3d", "direct3d", "moge"],
            category="image/transform",
            description="Crop Image to Mask without resizing: the same crop as the core node, at the image's own resolution, "
                        "plus the matching cropped mask. Pixal3D, Direct3D-V3 and MoGe resize their input themselves.",
            inputs=[
                IO.Image.Input("images"),
                IO.Mask.Input("masks"),
                IO.Float.Input("aspect_ratio", default=1.0, min=0.1, max=10.0, step=0.01, tooltip="Width / height of the crop."),
                IO.Float.Input("pad_factor", default=1.0, min=1.0, max=2.0, step=0.01, tooltip="Extra margin around the mask bounding box as a multiplier."),
                IO.Int.Input("grow_mask", default=0, min=-32, max=32, step=1, tooltip="Grow or shrink the mask by this many pixels before cropping."),
                IO.Color.Input("background", default="#000000", tooltip="Background color behind the masked subject."),
            ],
            outputs=[IO.Image.Output(display_name="images"), IO.Mask.Output(display_name="masks")],
        )

    @classmethod
    def execute(cls, images, masks, aspect_ratio, pad_factor, grow_mask, background) -> IO.NodeOutput:
        h = background.lstrip("#")
        bg_rgb = (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0) if len(h) == 6 else (0.0, 0.0, 0.0)
        images = images[..., :3]
        if masks.shape[0] == 1 and images.shape[0] > 1:
            masks = masks.expand(images.shape[0], -1, -1)
        elif masks.shape[0] != images.shape[0]:
            raise ValueError(f"Mask batch {masks.shape[0]} does not match image batch {images.shape[0]}")
        if masks.shape[-2:] != images.shape[1:3]:
            masks = comfy.utils.common_upscale(masks.unsqueeze(1).float(), images.shape[2], images.shape[1], "bilinear", "disabled").squeeze(1)

        crops = []
        for image, mask in zip(images, masks):
            # The core crop with its downscale limit set to the image's own size, so nothing is resized. Cropping a
            # white image onto black gives the mask exactly as the crop used it (grown, thresholded, padded).
            settings = dict(max_image_size=max(image.shape[:2]), pad_factor=pad_factor, mask_offset=grow_mask, aspect_ratio=aspect_ratio)
            crop = _crop_image_with_mask(image, mask, bg_rgb=bg_rgb, **settings)[0]
            crop_mask = _crop_image_with_mask(torch.ones_like(image), mask, bg_rgb=(0.0, 0.0, 0.0), **settings)[0][:, :1]
            crops.append((crop, crop_mask))

        # A batch must share one size: crops smaller than the largest are scaled up to it.
        width, height = max(c.shape[-1] for c, _ in crops), max(c.shape[-2] for c, _ in crops)
        out_images = torch.cat([comfy.utils.common_upscale(c, width, height, "lanczos", "disabled") if c.shape[-2:] != (height, width) else c for c, _ in crops])
        out_masks = torch.cat([comfy.utils.common_upscale(m, width, height, "bilinear", "disabled") if m.shape[-2:] != (height, width) else m for _, m in crops])
        device, dtype = comfy.model_management.intermediate_device(), comfy.model_management.intermediate_dtype()
        return IO.NodeOutput(out_images.movedim(1, -1).to(device=device, dtype=dtype), out_masks[:, 0].to(device=device, dtype=dtype))
