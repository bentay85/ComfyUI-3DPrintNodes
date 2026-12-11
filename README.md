# ComfyUI-3DPrintNodes

Custom nodes for taking generated meshes to a 3D print slicer.

- **Clean Mesh (Make Watertight)** - mesh in, mesh out. Makes a mesh watertight for slicing, so every edge is shared by exactly two faces. Use it after the core Remesh Mesh (`solid`) and Decimate Mesh nodes, which leave a few hundred bad edges, and before Smooth Mesh Normals and UV unwrapping. Only vertices and faces are kept.
- **Crop Image to Mask (Native Size)** - the core Crop Image to Mask without the resize: the same crop (mask growth, `aspect_ratio` as width / height, `pad_factor`, background) at the image's own resolution, plus the matching cropped mask. Pixal3D, Direct3D-V3 and MoGe resize their input themselves, so run MoGe once on it and feed the same crop to all three: MoGe's fov is for exactly the framing Pixal3D sees, and its normal map pairs with the cropped mask for Direct3D-V3. In a batch, smaller crops are scaled up to the largest.
- **Save Mesh as OBJ (Experimental)** - writes an `.obj` for slicers. With `max_colors` > 0 the base-color texture is quantized to flat per-face colors and written as materials in a `.mtl` file (for example for Snapmaker Orca filament mapping). Set `max_colors` to the number of filaments you print with. `color_smoothing` blends each face color with similar-colored neighbors before quantizing, to average out texture noise without blurring sharp edges. `color_detail_mm` splits large triangles where contrasting colors meet or where the texture has detail inside a triangle, so color edges and emblems stay sharp on low-poly parts. Also rotates Y-up to Z-up and scales the longest side to `size_mm`.
- **Save Mesh as STL** - writes a binary `.stl` for slicers: geometry only, no colors. Same `y_up_to_z_up` and `size_mm` options as the OBJ node. No extra libraries.
- **Pixal3D Camera Info** - the camera Pixal3D assumed for its input image, as a `camera_info` in the mesh's frame (on +Z looking at the origin, at `0.5 / tan(fov / 2)`, 1.1 times farther for multi-view). Wire it into Create Camera Orbit instead of Load 3D's camera to render and bake views of a Pixal3D mesh. Set or wire the same fov as Pixal3D Conditioning.

## Workflow

`workflows/pixal3d-direct3d-ultratex.json` takes one image to a textured, watertight mesh: background removal -> Crop Image to Mask (Native Size) -> MoGe (fov and normal map) -> Pixal3D coarse shape -> Direct3D-V3 at 1024 (the 1536 stage is bypassed) -> Remesh Mesh (`solid`) -> Decimate Mesh -> Clean Mesh -> UV unwrap -> UltraTex texture, with the crop at render size as UltraTex's reference. Its Model Links note lists every model, where it goes and which ones the graph does not load. Open it from the workflow menu (see Install), then pick your image in Load Image.

## Install

Run these from the ComfyUI folder (the one containing `main.py`), with ComfyUI's Python environment active.

Clone the nodes into `custom_nodes`:

    git clone https://github.com/bentay85/ComfyUI-3DPrintNodes custom_nodes/ComfyUI-3DPrintNodes

Install the requirements into the same environment:

    uv pip install -r custom_nodes/ComfyUI-3DPrintNodes/requirements.txt

Without uv, use `python -m pip install -r custom_nodes/ComfyUI-3DPrintNodes/requirements.txt`.

To have the workflow in ComfyUI's workflow menu, copy it into your user workflows:

    cp custom_nodes/ComfyUI-3DPrintNodes/workflows/pixal3d-direct3d-ultratex.json user/default/workflows/

Or drag the file onto the ComfyUI canvas. Then restart ComfyUI.

## Notes

- Clean Mesh checks the mesh as a slicer reads it, with vertices welded by position (`weld_tolerance`). It deletes the faces on every edge shared by more than two faces, fills every hole with PyMeshFix and drops loose pieces with fewer than 4 faces, repeating until every edge has exactly two faces. Only when a round stops making progress does it widen the deletion to every face touching a bad edge's vertices; widening from the start ate holes into thin two-layer cloth. It does not run PyMeshFix's full clean: that deletes self-intersecting regions and then all but the largest piece, which removed a character's head and most of another model. Slicers handle self-intersections.
- Clean Mesh outputs vertices and faces only (no normals, UVs or textures). Suggested order: Remesh Mesh (`solid`, resolution 1024) -> Decimate Mesh -> Clean Mesh -> Smooth Mesh Normals -> UV unwrap. On a Direct3D-V3 figure this took 280 bad edges to 0 in about 40 s.
- Remesh Mesh's `sign_mode.fill` decides how large an opening it closes. 20 suits full figures. For busts and other models cut off at the bottom, use about 5: at 20 the open base stayed open and the result was a paper-thin skin with holes, while 5 gave a solid with a closed base. 0 shrink-wraps the model and covers detail such as faces.
- Busts may also need a Remesh Mesh (`solid`, `fill` about 5) before Direct3D-V3, between Pixal3D and Direct3D-V3 Conditioning's `mesh`. Pixal3D tends to build a bust as an open, paper-thin surface, and Direct3D-V3 reads its input as an inside/outside field that is only reliable for closed meshes, so it refines a muddled shape: on one bust its output had about 10,000 pieces and 619k non-manifold edges. Remeshing first gives it a closed solid to refine. Not yet tested end to end. Keep the Remesh after Direct3D-V3 either way: its output is never clean enough to skip it.
- Each face's color is the average of 16 texture samples. Colors are clustered in OKLab with lightness at half weight, because baked textures shade the same paint differently from view to view; groups of palette colors that are all nearly identical to each other are merged (complete linkage, so a ramp of shades does not chain into one color), so fewer than `max_colors` may be written.
- Palette slots freed by merging go to the most common color no palette entry is close to, so small distinct features such as eyes get their own color.
- `min_region_mm2` measures patches by surface area, not face count, so a large area on a low-poly part (a shield face) is not mistaken for noise while dense areas (a face) do not protect noise.
- Detail is limited by face size. `color_detail_mm` splits triangles longer than this that touch a contrasting color or have one inside them (their neighbors are split too, so the mesh stays closed), up to 8 passes, and recolors the pieces from the texture, choosing only between the colors already meeting there or found inside.

## License

MIT, see `LICENSE`. This covers the code here only: the models the workflow uses have their own licenses, listed in its Model Links note.
