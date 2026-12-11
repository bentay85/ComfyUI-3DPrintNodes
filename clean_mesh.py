import logging

import numpy as np
import pymeshfix
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from comfy_api.latest import IO, Types
from comfy_extras.nodes_save_3d import get_mesh_batch_item, pack_variable_mesh_batch


def weld_mesh(vertices, faces, tolerance):
    # Weld vertices closer than tolerance (0: identical positions only), then drop degenerate/duplicate faces and unused
    # vertices.
    keys = np.round(vertices / tolerance).astype(np.int64) if tolerance > 0 else vertices
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    vertices = vertices[first]
    faces = inverse.reshape(-1)[faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(keep)]
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(faces.shape)


def drop_small_pieces(vertices, faces):
    # Pieces of fewer than 4 faces (edge-connected) cannot enclose a volume: loose sheets, or specks simplifying
    # flattened into two back-to-back triangles. Drop them.
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    graph = coo_matrix((np.ones(same.sum()), (owner[:-1][same], owner[1:][same])), shape=(len(faces),) * 2)
    _, piece = connected_components(graph, directed=False)
    faces = faces[np.bincount(piece)[piece] >= 4]
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(faces.shape)


def repair_mesh(vertices, faces, tolerance):
    # Make the mesh watertight as a slicer reads it, with vertices welded by position: delete the faces on every edge
    # shared by more than two faces, fill every hole (PyMeshFix), and repeat until each edge has exactly two faces.
    # When a round stops making progress, widen the deletion to every face touching a bad edge's vertices, open edges
    # included. Widening from the start is quicker but eats thin two-layer cloth that the fill cannot rebuild.
    # PyMeshFix's full clean is not used: it deletes self-intersecting regions and then everything but the largest
    # piece, which cut off a head and most of another model. Slicers handle self-intersections.
    widen, previous = False, None
    for _ in range(20):
        vertices, faces = weld_mesh(vertices, faces, tolerance)
        boundary, non_manifold = count_edges(faces)
        if boundary == 0 and non_manifold == 0:
            break
        if previous is not None and boundary + non_manifold > 0.8 * previous:
            widen = True
        previous = boundary + non_manifold
        edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
        if widen:
            bad = np.zeros(len(vertices), dtype=bool)
            bad[edges[(counts != 2)[inverse]]] = True
            faces = faces[~bad[faces].any(axis=1)]
        else:
            faces = faces[~(counts > 2)[inverse].reshape(-1, 3).any(axis=1)]
        mesh = pymeshfix.PyTMesh()
        mesh.set_quiet(True)
        mesh.load_array(vertices.astype(np.float64), faces.astype(np.int32))
        mesh.fill_small_boundaries(0, True)
        vertices, faces = drop_small_pieces(*mesh.return_arrays())
    # Weld once more so the counts logged afterwards are what a slicer sees, even if 20 rounds were not enough.
    return weld_mesh(vertices, faces, tolerance)


def count_edges(faces):
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum())


class CleanMesh(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="CleanMesh",
            display_name="Clean Mesh (Make Watertight)",
            search_aliases=["watertight", "repair mesh", "fix non-manifold", "fill holes", "meshfix"],
            category="3d",
            description="Makes a mesh watertight for slicing: every edge ends up shared by exactly two faces. Run it after Remesh Mesh "
                        "and Decimate Mesh, which leave a few hundred bad edges, and before Smooth Mesh Normals and UV unwrapping, "
                        "since only vertices and faces are kept.",
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.Float.Input("weld_tolerance", default=1e-5, min=0.0, max=1.0, step=1e-6, tooltip="Merge vertices closer than this (mesh units), as a slicer does, before checking edges. 0 merges only vertices at identical positions."),
            ],
            outputs=[IO.Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, mesh: Types.MESH, weld_tolerance: float) -> IO.NodeOutput:
        all_vertices, all_faces = [], []
        for i in range(mesh.vertices.shape[0]):
            vertices, faces = get_mesh_batch_item(mesh, i)[:2]
            device = vertices.device
            vertices, faces = vertices.float().cpu().numpy(), faces.cpu().numpy().astype(np.int64)
            before = count_edges(weld_mesh(vertices, faces, weld_tolerance)[1])
            vertices, faces = repair_mesh(vertices, faces, weld_tolerance)
            boundary, non_manifold = count_edges(faces)
            logging.info(f"CleanMesh: {before[0]} open and {before[1]} non-manifold edges in, {boundary} and {non_manifold} out; {len(faces)} faces")
            all_vertices.append(torch.from_numpy(np.ascontiguousarray(vertices, dtype=np.float32)).to(device))
            all_faces.append(torch.from_numpy(faces.astype(np.int64)).to(device))
        return IO.NodeOutput(pack_variable_mesh_batch(all_vertices, all_faces))
