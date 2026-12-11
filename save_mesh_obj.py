import logging
import os

import numpy as np
from scipy.cluster.vq import kmeans2, vq
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

import folder_paths
from comfy_api.latest import IO, Types
from comfy_extras.nodes_save_3d import get_mesh_batch_item

# Baked textures shade the same paint differently from view to view, so lightness counts half as much as hue.
LIGHTNESS_WEIGHT = 0.5
# Palette entries closer than this (in weighted OKLab) are one color.
MERGE_DISTANCE = 0.045
# Only colors at least this far apart get finer triangles between them; refining edges between similar colors
# costs many faces for little visible gain.
DETAIL_CONTRAST = 0.12


def triangle_samples(n=4):
    # Barycentric centers of the n*n sub-triangles of a triangle split into an n-by-n grid.
    points = []
    for i in range(n):
        for j in range(n - i):
            points.append(((i + 1 / 3) / n, (j + 1 / 3) / n))
            if i + j < n - 1:
                points.append(((i + 2 / 3) / n, (j + 2 / 3) / n))
    points = np.array(points, dtype=np.float32)
    return np.c_[1 - points.sum(axis=1), points]


TRIANGLE_SAMPLES = triangle_samples()


def srgb_to_oklab(rgb):
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(linear @ np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float32).T)
    lab = lms @ np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float32).T
    return lab * np.array([LIGHTNESS_WEIGHT, 1, 1], dtype=np.float32)


def sample_texture(face_uvs, texture):
    # Texture colors at 16 points spread over each triangle.
    height, width = texture.shape[:2]
    uv = np.einsum("sk,fkc->fsc", TRIANGLE_SAMPLES, face_uvs)
    x = np.clip((uv[..., 0] * (width - 1) + 0.5).astype(np.int64), 0, width - 1)
    y = np.clip((uv[..., 1] * (height - 1) + 0.5).astype(np.int64), 0, height - 1)
    return texture[y, x]


def sample_faces(face_uvs, texture):
    # Average the samples, so one noisy texel does not decide a face's color.
    rgb = sample_texture(face_uvs, texture)
    return rgb.mean(axis=1), srgb_to_oklab(rgb).mean(axis=1)


def face_areas(vertices, faces):
    corners = vertices[faces]
    return np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1) / 2


def face_adjacency(faces):
    # Faces sharing an edge.
    edges = np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(faces)), 3)
    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges, owner = edges[order], owner[order]
    same = (edges[1:] == edges[:-1]).all(axis=1)
    a, b = owner[:-1][same], owner[1:][same]
    return coo_matrix((np.ones(2 * len(a), dtype=np.float32), (np.r_[a, b], np.r_[b, a])), shape=(len(faces),) * 2).tocsr()


def cluster_means(values, labels, palette):
    counts = np.bincount(labels, minlength=len(palette))
    sums = np.stack([np.bincount(labels, values[:, k], minlength=len(palette)) for k in range(values.shape[1])], axis=1)
    return np.where(counts[:, None] > 0, sums / np.maximum(counts, 1)[:, None], palette)


def merge_close_colors(lab, labels, palette):
    # Merge palette entries that are all within MERGE_DISTANCE of each other (complete linkage). Merging the closest
    # pair over and over instead chains along a ramp of shades, and collapsed a whole dark model into two colors.
    if len(palette) > 1:
        groups = fcluster(linkage(palette, "complete"), MERGE_DISTANCE, "distance") - 1
        palette = cluster_means(lab, groups[labels], np.zeros((groups.max() + 1, 3)))
        labels, _ = vq(lab, palette)
        palette = cluster_means(lab, labels, palette)
    return labels, palette


def add_missed_colors(lab, labels, palette, max_colors):
    # Clustering favors large areas, so a small distinct feature such as an iris can end up sharing a color with
    # something else. Give palette slots freed by merging to the most common color no entry is close to.
    while len(palette) < max_colors:
        missed = lab[np.linalg.norm(lab - palette[labels], axis=1) >= MERGE_DISTANCE]
        if len(missed) == 0:
            break
        _, bins, counts = np.unique(np.round(missed / 0.02).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
        seed = missed[bins.reshape(-1) == counts.argmax()].mean(axis=0)
        group = missed[np.linalg.norm(missed - seed, axis=1) < MERGE_DISTANCE]
        if len(group) < len(lab) * 0.0005:
            break
        palette = np.vstack([palette, group.mean(axis=0)])
        labels, _ = vq(lab, palette)
        palette = cluster_means(lab, labels, palette)
    return labels, palette


def merge_small_regions(labels, adjacency, areas, min_area, palette):
    # Reassign each small connected same-color region to the neighboring color it borders most. Size is surface
    # area, not face count, so a large low-poly area such as a shield face is not mistaken for noise. The size
    # limit shrinks as the two colors differ more, so faint noise merges away while eyes, stripes and emblems stay.
    count = len(palette)
    a, b = adjacency.nonzero()
    while True:
        same = labels[a] == labels[b]
        graph = coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(labels),) * 2)
        regions, region = connected_components(graph, directed=False)
        sizes = np.bincount(region, areas, minlength=regions)
        # Only a region smaller than all its neighbors merges per pass, so two small neighbors never swap colors.
        rank = np.empty(regions, dtype=np.int64)
        rank[np.lexsort((np.arange(regions), sizes))] = np.arange(regions)
        border = ~same
        smallest_neighbor = np.full(regions, regions)
        np.minimum.at(smallest_neighbor, region[a[border]], rank[region[b[border]]])
        votes = np.bincount(region[a[border]] * count + labels[b[border]], minlength=regions * count).reshape(regions, count)
        target = votes.argmax(axis=1)
        region_label = np.empty(regions, dtype=labels.dtype)
        region_label[region] = labels
        contrast = np.linalg.norm(palette[region_label] - palette[target], axis=1)
        merge = (sizes < min_area * np.maximum(1 - contrast / 0.15, 0.05)) & (rank < smallest_neighbor) & (votes.sum(axis=1) > 0)
        if not merge.any():
            return labels
        labels = np.where(merge[region], target[region], labels)


def quantize_faces(vertices, faces, rgb, lab, max_colors, smoothing, min_region_mm2):
    # Blur face colors over similar neighbors, cluster them into a palette in OKLab, merge near-identical
    # palette entries, refill freed slots with missed colors, then merge tiny color regions into their neighbors.
    adjacency = face_adjacency(faces)
    a, b = adjacency.nonzero()
    for _ in range(smoothing):
        # Neighbors only count in proportion to how close their color is, so noise averages out but edges stay sharp.
        weight = np.exp(-((lab[a] - lab[b]) ** 2).sum(axis=1) / 0.002)
        total = 1 + np.bincount(a, weight, minlength=len(lab))
        lab = (lab + np.stack([np.bincount(a, weight * lab[b, k], minlength=len(lab)) for k in range(3)], axis=1)) / total[:, None]
    # Sample faces so each color contributes the square root of its face count: small features like eyes
    # can claim a palette entry, but the faint blends between baked views do not.
    _, bins, counts = np.unique(np.round(lab / 0.02).astype(np.int64), axis=0, return_inverse=True, return_counts=True)
    weight = counts[bins.reshape(-1)] ** -0.5
    rng = np.random.default_rng(0)
    sample = lab[rng.choice(len(lab), 100000, p=weight / weight.sum())]
    palette, _ = kmeans2(sample, min(max_colors, len(counts)), minit="++", seed=rng)
    labels, _ = vq(lab, palette)
    labels, palette = merge_close_colors(lab, labels, cluster_means(lab, labels, palette))
    labels, palette = add_missed_colors(lab, labels, palette, max_colors)
    if min_region_mm2 > 0:
        labels = merge_small_regions(labels, adjacency, face_areas(vertices, faces), min_region_mm2, palette)
    _, labels = np.unique(labels, return_inverse=True)
    palette = cluster_means(lab, labels, np.zeros((labels.max() + 1, 3)))
    return labels, palette, np.clip(cluster_means(rgb, labels, np.zeros_like(palette)), 0, 1)


def subdivide_color_detail(vertices, faces, face_uvs, labels, palette, texture, max_edge):
    # Split each triangle longer than max_edge that touches a contrasting color or has one inside it into
    # four (its neighbors into two or three, so the surface stays closed), and recolor the pieces from the texture,
    # so color edges follow the texture instead of the original triangles. Pieces only choose between the colors
    # already meeting there or found inside the triangle, so no new speckles appear.
    adjacency = face_adjacency(faces)
    a, b = adjacency.nonzero()
    target = np.zeros(len(faces), dtype=bool)
    target[a[np.linalg.norm(palette[labels[a]] - palette[labels[b]], axis=1) >= DETAIL_CONTRAST]] = True
    candidates = np.repeat(labels[:, None], 5, axis=1)
    slot = np.arange(len(a)) - np.searchsorted(a, a)
    keep = slot < 3
    candidates[a[keep], slot[keep] + 1] = labels[b[keep]]
    long = np.linalg.norm(vertices[faces] - vertices[faces[:, [1, 2, 0]]], axis=2).max(axis=1) > max_edge
    big = np.flatnonzero(long)
    # A quarter of a triangle's samples nearest another palette color means detail inside it, such as an emblem.
    inside, _ = vq(srgb_to_oklab(sample_texture(face_uvs[big], texture)).reshape(-1, 3), palette)
    inside = inside.reshape(len(big), -1)
    votes = np.bincount((np.arange(len(big))[:, None] * len(palette) + inside).ravel(), (inside != labels[big, None]).ravel(), minlength=len(big) * len(palette)).reshape(len(big), len(palette))
    contrast = np.linalg.norm(palette[votes.argmax(axis=1)] - palette[labels[big]], axis=1)
    target[big] |= (votes.max(axis=1) >= TRIANGLE_SAMPLES.shape[0] / 4) & (contrast >= DETAIL_CONTRAST)
    candidates[big, 4] = votes.argmax(axis=1)
    target &= long

    edges, edge_ids = np.unique(np.sort(faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1), axis=0, return_inverse=True)
    edge_ids = edge_ids.reshape(-1, 3)
    split = np.zeros(len(edges), dtype=bool)
    split[edge_ids[target]] = True
    midpoint = np.full(len(edges), -1)
    midpoint[split] = len(vertices) + np.arange(split.sum())
    vertices = np.concatenate([vertices, vertices[edges[split]].mean(axis=1)])

    # Rotate each face so its split edges come first: edge k runs from corner k to corner k + 1.
    face_split = split[edge_ids]
    splits = face_split.sum(axis=1)
    shift = np.where(splits == 1, face_split.argmax(axis=1), np.where(splits == 2, (np.argmin(face_split, axis=1) + 1) % 3, 0))
    order = (np.arange(3) + shift[:, None]) % 3
    rows = np.arange(len(faces))[:, None]
    c, u = faces[rows, order], face_uvs[rows, order]
    m, w = midpoint[edge_ids][rows, order], (u + u[:, [1, 2, 0]]) / 2

    pieces = {1: [(0, 3, 2), (3, 1, 2)], 2: [(3, 1, 4), (0, 3, 4), (0, 4, 2)], 3: [(0, 3, 5), (3, 1, 4), (5, 4, 2), (3, 4, 5)]}
    corners, uvs = np.concatenate([c, m], axis=1), np.concatenate([u, w], axis=1)
    new_faces, new_uvs, parents = [faces[splits == 0]], [face_uvs[splits == 0]], [np.flatnonzero(splits == 0)]
    for count, triangles in pieces.items():
        index = np.flatnonzero(splits == count)
        for triangle in triangles:
            new_faces.append(corners[index][:, triangle])
            new_uvs.append(uvs[index][:, triangle])
            parents.append(index)
    faces, face_uvs, parent = np.concatenate(new_faces), np.concatenate(new_uvs), np.concatenate(parents)

    labels = labels[parent]
    recolor = np.flatnonzero(target[parent])
    _, lab = sample_faces(face_uvs[recolor], texture)
    options = candidates[parent[recolor]]
    labels[recolor] = options[np.arange(len(recolor)), np.linalg.norm(lab[:, None] - palette[options], axis=2).argmin(axis=1)]
    # New islands smaller than two original triangles are noise: give them the color they border most.
    a, b = face_adjacency(faces).nonzero()
    same = labels[a] == labels[b]
    regions, region = connected_components(coo_matrix((np.ones(same.sum()), (a[same], b[same])), shape=(len(faces),) * 2), directed=False)
    recolored = np.zeros(len(faces), dtype=bool)
    recolored[recolor] = True
    dust = (np.bincount(region, minlength=regions) < 8) & (np.bincount(region, ~recolored, minlength=regions) == 0)
    votes = np.bincount(region[a[~same]] * len(palette) + labels[b[~same]], minlength=regions * len(palette)).reshape(regions, len(palette))
    dust &= votes.sum(axis=1) > 0
    labels = np.where(dust[region], votes.argmax(axis=1)[region], labels)
    return vertices, faces, face_uvs, labels


def write_obj(path, vertices, faces, labels=None, palette=None):
    stem = os.path.splitext(path)[0]
    with open(path, "w", newline="\n") as f:
        f.write("# Exported from ComfyUI\n")
        if labels is not None:
            f.write(f"mtllib {os.path.basename(stem)}.mtl\n")
        np.savetxt(f, vertices, fmt="v %.6f %.6f %.6f")
        if labels is None:
            np.savetxt(f, faces + 1, fmt="f %d %d %d")
            return
        names = {}
        for label in np.unique(labels):
            r, g, b = np.round(palette[label] * 255).astype(int)
            names[label] = f"color_{label:02d}_{r:02x}{g:02x}{b:02x}"
            f.write(f"g {names[label]}\nusemtl {names[label]}\n")
            np.savetxt(f, faces[labels == label] + 1, fmt="f %d %d %d")
    with open(stem + ".mtl", "w", newline="\n") as f:
        for label, name in names.items():
            f.write(f"newmtl {name}\nKd {palette[label][0]:.6f} {palette[label][1]:.6f} {palette[label][2]:.6f}\nd 1\n\n")


class SaveMeshOBJ(IO.ComfyNode):
    @classmethod
    def define_schema(cls):
        return IO.Schema(
            node_id="SaveMeshOBJ",
            display_name="Save Mesh as OBJ (Experimental)",
            search_aliases=["export obj", "save obj", "slicer", "3d print"],
            category="3d",
            description="Save a mesh as .obj for 3D print slicers. Without max_colors it is geometry only; otherwise the texture is quantized to flat per-face colors written as materials in a .mtl file.",
            is_output_node=True,
            inputs=[
                IO.Mesh.Input("mesh"),
                IO.String.Input("filename_prefix", default="3d/ComfyUI"),
                IO.Boolean.Input("y_up_to_z_up", default=True, tooltip="Rotate from Y-up (ComfyUI/glTF) to Z-up (slicers) so the model is not lying on its back."),
                IO.Int.Input("max_colors", default=8, min=0, max=15, tooltip="Quantize the mesh texture to at most this many flat colors, written as OBJ materials (.mtl). Set it to the number of filaments you will print with, so the slicer does not have to merge colors itself. Near-identical colors are merged, so fewer may be written. Needs a mesh with UVs and a texture; 0 saves geometry only."),
                IO.Int.Input("color_smoothing", default=5, min=0, max=100, tooltip="Passes of blending each face color with similar-colored neighbors before quantizing, to average out texture noise without blurring sharp edges."),
                IO.Float.Input("min_region_mm2", default=25.0, min=0.0, max=10000.0, step=1.0, tooltip="Color patches smaller than this area (mm², after scaling to size_mm) are merged into the neighboring color they border most. The limit shrinks for patches that contrast strongly with their surroundings, so eyes and emblems stay. Raise for larger, cleaner color regions; 0 disables."),
                IO.Float.Input("size_mm", default=100.0, min=0.0, max=100000.0, step=1.0, tooltip="Scale so the longest side is this many millimeters (slicers read OBJ units as mm). 0 keeps the original size."),
                IO.Float.Input("color_detail_mm", default=0.4, min=0.0, max=10.0, step=0.05, tooltip="Split triangles longer than this (mm) where colors meet or where the texture has detail inside a triangle, such as an emblem on a low-poly shield, and recolor the pieces from the texture. Smaller values give sharper color edges and more faces; around the nozzle width is enough. 0 disables."),
            ],
        )

    @classmethod
    def execute(cls, mesh: Types.MESH, filename_prefix: str, y_up_to_z_up: bool, max_colors: int, color_smoothing: int, min_region_mm2: float, size_mm: float, color_detail_mm: float) -> IO.NodeOutput:
        full_output_folder, filename, counter, _, _ = folder_paths.get_save_image_path(filename_prefix, folder_paths.get_output_directory())
        os.makedirs(full_output_folder, exist_ok=True)

        for i in range(mesh.vertices.shape[0]):
            vertices, faces, _, uvs, _ = get_mesh_batch_item(mesh, i)
            if vertices.shape[0] == 0 or faces.shape[0] == 0:
                logging.warning(f"SaveMeshOBJ: skipping empty mesh at batch index {i}")
                continue
            vertices, faces = vertices.float().cpu().numpy(), faces.cpu().numpy().astype(np.int64)
            face_uvs = uvs.float().cpu().numpy()[faces] if uvs is not None else None
            # Unwrapping duplicates vertices along UV seams; share them again so the surface is closed.
            vertices, inverse = np.unique(vertices, axis=0, return_inverse=True)
            faces = inverse.reshape(-1)[faces]
            if size_mm > 0:
                vertices = vertices * (size_mm / (vertices.max(axis=0) - vertices.min(axis=0)).max())
            labels = palette = None
            if max_colors > 0:
                if face_uvs is None or mesh.texture is None:
                    logging.warning("SaveMeshOBJ: mesh has no UVs or texture, saving geometry only")
                else:
                    texture = mesh.texture[i].float().cpu().numpy()
                    rgb, lab = sample_faces(face_uvs, texture)
                    labels, palette_lab, palette = quantize_faces(vertices, faces, rgb, lab, max_colors, color_smoothing, min_region_mm2)
                    # Each pass halves the split triangles; 8 passes refine triangles up to 256 times color_detail_mm.
                    for _ in range(8 if color_detail_mm > 0 else 0):
                        count = len(faces)
                        vertices, faces, face_uvs, labels = subdivide_color_detail(vertices, faces, face_uvs, labels, palette_lab, texture, color_detail_mm)
                        if len(faces) == count:
                            break
            if y_up_to_z_up:
                vertices = np.stack([vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1)
            write_obj(os.path.join(full_output_folder, f"{filename}_{counter:05}_.obj"), vertices, faces, labels, palette)
            counter += 1
        return IO.NodeOutput()
