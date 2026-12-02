# Vendored viewer

The files below were copied from
`C:\Users\guff\.workbuddy\skills\mechanical-drawing-tutor` on 2026-12-02.
The repository snapshot contains no separate upstream license or revision
identifier for these files.

| Vendored scripts | Vendored assets |
| --- | --- |
| `cad_projection.py` | `assets/cad-viewer.js` |
| `font_support.py` | `assets/interactive-lesson.html` |
| `four_view_sheet.py` | |
| `interactive_lesson.py` | |
| `mesh_export.py` | |
| `render_scene.py` | |
| `runtime_support.py` | |
| `step_export.py` | |

`cad_projection.py:_VIEWS` matches `gongtu_v2.utils.coords.HLR_FRAMES`
identically, including the isometric frame. The first-angle orthographic
projections are front `(x, z)`, top `(x, y)`, and left `(-y, z)`.
The observer depths are `-y`, `+z`, and `-x`, respectively.
`tests/unit/test_coords.py` checks frame equality and real OCCT projection and
visibility on an asymmetric tetrahedron.
