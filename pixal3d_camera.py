import math

from comfy_api.latest import IO
from comfy_extras.nodes_camera import _lookat_camera_info


class Pixal3DCameraInfo(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="Pixal3DCameraInfo",
            display_name="Pixal3D Camera Info",
            search_aliases=["pixal3d camera", "input camera", "front camera", "trellis camera"],
            category="3d",
            description="The camera Pixal3D assumed for its input image, as a camera_info in the frame of the mesh it "
                        "decodes: on +Z looking at the origin, at the distance where the unit cube fills the image width. "
                        "Use it as the first camera of Create Camera Orbit to render and bake views of a Pixal3D mesh.",
            inputs=[
                IO.Float.Input("fov", default=49.13, min=1.0, max=170.0, step=0.01,
                               tooltip="The fov set on, or wired into, Pixal3D Conditioning (horizontal, degrees). For "
                                       "Pixal3D Multi-View Conditioning use its fov and turn on multi_view."),
                IO.Boolean.Input("multi_view", default=False,
                                 tooltip="Pixal3D Multi-View Conditioning frames the object at 1/1.1 of the image, so its "
                                         "cameras are 1.1 times farther away."),
            ],
            outputs=[IO.Load3DCamera.Output(display_name="camera_info")],
        )

    @classmethod
    def execute(cls, fov: float, multi_view: bool) -> IO.NodeOutput:
        distance = (1.1 if multi_view else 1.0) * 0.5 / math.tan(math.radians(fov) / 2)
        # Square input images, so the vertical fov camera_info expects equals Pixal3D's horizontal one.
        return IO.NodeOutput(_lookat_camera_info([0.0, 0.0, distance], [0.0, 0.0, 0.0], fov, "cpu"))
