import logging
import os

import numpy as np

import folder_paths
from comfy_api.latest import IO, Types
from comfy_extras.nodes_save_3d import get_mesh_batch_item

STL_FACE = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])


def write_stl(path, vertices, faces):
    # Binary STL: 80-byte header, face count, then per face a unit normal, three corners and an unused attribute.
    corners = vertices[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    data = np.zeros(len(faces), dtype=STL_FACE)
    data["normal"] = normals
    data["vertices"] = corners
    with open(path, "wb") as f:
        f.write(b"ComfyUI-3DPrintNodes".ljust(80, b" "))
        f.write(np.uint32(len(faces)).tobytes())
        f.write(data.tobytes())


class SaveMeshSTL(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SaveMeshSTL",
            display_name="Save Mesh as STL",
            search_aliases=["export stl", "save stl", "slicer", "3d print"],
            category="3d",
            description="Save a mesh as binary .stl for 3D print slicers. STL holds geometry only, no colors.",
            is_output_node=True,
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.String.Input("filename_prefix", default="3d/ComfyUI"),
                IO.Boolean.Input("y_up_to_z_up", default=True, tooltip="Rotate from Y-up (ComfyUI/glTF) to Z-up (slicers) so the model is not lying on its back."),
                IO.Float.Input("size_mm", default=100.0, min=0.0, max=100000.0, step=1.0, tooltip="Scale so the longest side is this many millimeters (slicers read STL units as mm). 0 keeps the original size."),
            ],
        )

    @classmethod
    def execute(cls, mesh: Types.MESH, filename_prefix: str, y_up_to_z_up: bool, size_mm: float) -> IO.NodeOutput:
        full_output_folder, filename, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        os.makedirs(full_output_folder, exist_ok=True)

        for i in range(mesh.vertices.shape[0]):
            vertices, faces = get_mesh_batch_item(mesh, i)[:2]
            if vertices.shape[0] == 0 or faces.shape[0] == 0:
                logging.warning(f"SaveMeshSTL: skipping empty mesh at batch index {i}")
                continue
            vertices, faces = vertices.double().cpu().numpy(), faces.cpu().numpy().astype(np.int64)
            if size_mm > 0:
                vertices = vertices * (size_mm / (vertices.max(axis=0) - vertices.min(axis=0)).max())
            if y_up_to_z_up:
                vertices = np.stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1)
            write_stl(os.path.join(full_output_folder, f"{filename}_{counter:05}_.stl"), vertices, faces)
            counter += 1
        return IO.NodeOutput()
