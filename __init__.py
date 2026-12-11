from typing_extensions import override

from comfy_api.latest import ComfyExtension, IO

from .clean_mesh import CleanMesh
from .crop_native import CropImageToMaskNative
from .pixal3d_camera import Pixal3DCameraInfo
from .save_mesh_obj import SaveMeshOBJ
from .save_mesh_stl import SaveMeshSTL


class PrintNodesExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[IO.ComfyNode]]:
        return [CleanMesh, CropImageToMaskNative, SaveMeshOBJ, SaveMeshSTL, Pixal3DCameraInfo]


async def comfy_entrypoint() -> PrintNodesExtension:
    return PrintNodesExtension()
