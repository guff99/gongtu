"""Compose a plain black three-view drawing with a lower-right isometric view.

Input curves are already projected, with model units and Y up. This module
lays out views; it never infers a solid from a photograph.
"""
import argparse
import math
from pathlib import Path

VIEWS = ('front', 'left', 'top', 'iso')


def compose_four_views(projections, centers=None, given_views=('front','top'),
                       width=1440, labels=False, iso_hidden=False, *, construction=False):
    if isinstance(width, bool) or not isinstance(width, (int,float)) or not math.isfinite(width) or width<400:
        raise ValueError('width must be a finite number >= 400')
    if not isinstance(labels,bool) or not isinstance(iso_hidden,bool):
        raise ValueError('labels and iso_hidden must be booleans')
    if not set(given_views).issubset(VIEWS):
        raise ValueError('given_views contains an unsupported view')
    centers = centers or {}
    for view in VIEWS:
        p=projections[view]
        box=p['bounds']
        if len(box)!=4 or not all(math.isfinite(v) for v in box):
            raise ValueError(f'{view}: bounds must be four finite numbers')
        if box[2]<=box[0] or box[3]<=box[1] or not p['visible']:
            raise ValueError(f'{view}: nonempty, two-dimensional projection required')
    f,t,l,i=(projections[v]['bounds'] for v in ('front','top','left','iso'))
    xmin,xmax=min(f[0],t[0]),max(f[2],t[2])
    zmin,zmax=min(f[1],l[1]),max(f[3],l[3])
    depth=max(t[3]-t[1],l[2]-l[0])
    margin=width*.045
    gutter=width*.10
    cell=(width-2*margin-gutter)/2
    scale=min(cell/(xmax-xmin),cell/(l[2]-l[0]),width*.42/(zmax-zmin),width*.42/depth)
    front_x=margin+(cell-scale*(xmax-xmin))/2-scale*xmin
    baseline=margin+scale*zmax
    lower_top=margin+scale*(zmax-zmin)+gutter
    right_left=margin+cell+gutter
    left_x=right_left+(cell-scale*(l[2]-l[0]))/2-scale*l[0]
    iso_scale=min(cell/(i[2]-i[0]),cell/(i[3]-i[1]))
    iso_x=right_left+(cell-iso_scale*(i[2]-i[0]))/2-iso_scale*i[0]
    iso_y=lower_top+iso_scale*i[3]
    iso_top = lower_top
    if construction:
        iso_top += scale * depth + margin
        iso_y += scale * depth + margin
    frames={
        'front':(front_x,baseline,scale),
        'top':(front_x,lower_top+scale*t[3],scale),
        'left':(left_x,baseline,scale),
        'iso':(iso_x,iso_y,iso_scale),
    }
    scene=dict(version=1,title='三视图与轴测线框图',width=width,
               height=max(lower_top+scale*(t[3]-t[1]),iso_top+iso_scale*(i[3]-i[1]))+margin,
               elements=[])
    elements=scene['elements']
    for view in VIEWS:
        ox,oy,s=frames[view]
        layer='given' if view in given_views else 'solution'
        def transform(points):
            return [[ox+s*x,oy-s*y] for x,y in points]
        for n,points in enumerate(centers.get(view,())):
            elements.append(dict(id=f'{view}-center-{n}',type='polyline',
                                 layer='center' if view in given_views else 'solution',
                                 points=transform(points),color='#000000',width=width*.00095,
                                 opacity=1,line_type='center'))
        # Hidden curves precede visible ones: visible wins at coincident projections.
        for group in ('hidden','visible'):
            if view=='iso' and group=='hidden' and not iso_hidden:
                continue
            for n,points in enumerate(projections[view][group]):
                elements.append(dict(id=f'{view}-{group}-{n}',type='polyline',layer=layer,
                                     points=transform(points),color='#000000',opacity=1,
                                     width=width*(.003 if group=='visible' else .00155),
                                     line_type='visible' if group=='visible' else 'hidden'))
        if labels:
            caption={'front':'主视图','top':'俯视图','left':'左视图','iso':'轴测线框图'}[view]
            box=projections[view]['bounds']
            elements.append(dict(id=f'{view}-label',type='text',layer=layer,
                                 at=[ox+s*box[0],oy-s*box[3]-width*.018],
                                 text=caption,size=width*.016,color='#000000'))
    return scene


def _feature_points(paths, tolerance, limit=8):
    points = set()
    for path in paths:
        points.update((tuple(path[0]), tuple(path[-1])))
        for axis in (0, 1):
            points.add(tuple(min(path, key=lambda p: (p[axis], p[1 - axis]))))
            points.add(tuple(max(path, key=lambda p: (p[axis], p[1 - axis]))))
    if not points:
        return []
    remaining = sorted(points)
    selected = [remaining.pop(0)]
    while remaining and len(selected) < limit:
        point = max(remaining, key=lambda p: min(math.dist(p, q) for q in selected))
        if min(math.dist(point, q) for q in selected) < tolerance:
            break
        remaining.remove(point)
        selected.append(point)
    return selected


def _projector_start(paths, axis, position, *, forward):
    """Find the source stroke meeting the shared coordinate closest to the target."""
    hits = []
    for path in paths:
        for a, b in zip(path, path[1:]):
            lo, hi = sorted((a[axis], b[axis]))
            if not lo - 1e-6 <= position <= hi + 1e-6:
                continue
            other = 1 - axis
            if hi - lo < 1e-6:
                hits.extend((a[other], b[other]))
            else:
                fraction = (position - a[axis]) / (b[axis] - a[axis])
                hits.append(a[other] + fraction * (b[other] - a[other]))
    if not hits:
        # A shared coordinate can run through a gap in the printed outline.
        hits = [p[1 - axis] for path in paths for p in path]
    return (max if forward else min)(hits)


def left_projectors(front, top, left, elbow):
    """Height transfer from front, and depth transfer from top via the miter."""
    return (("height", [front, left]), ("width", [top, elbow, left]))


def add_orthographic_construction_traces(scene):
    """Construct first-angle projectors in the sheet's existing pixel coordinates."""
    paths = {view: [e["points"] for e in scene["elements"] if e["view"] == view]
             for view in ("front", "top", "left")}
    targets = {view: [e["points"] for e in scene["elements"]
                      if e["view"] == view and e["layer"] == "solution"]
               for view in paths}
    margin = scene["width"] * .045
    z_floor = max(p[1] for view in ("front", "left") for path in paths[view] for p in path)
    y_near = min(p[1] for path in paths["top"] for p in path)
    x_near = min(p[0] for path in paths["left"] for p in path)
    # The top and left use the same depth scale. Their corresponding near
    # edges must be at equal distance from the elbow, even in unequal cells.
    oy = (z_floor + y_near) / 2
    ox = x_near - (y_near - oy)
    depth = max(max(p[0] - ox for path in paths["left"] for p in path),
                max(p[1] - oy for path in paths["top"] for p in path))
    traces = []

    def draw(id_, points, *, axis=False):
        if math.dist(points[0], points[-1]) < 1e-6:
            return
        traces.append({"id": id_, "type": "polyline", "points": points, "layer": "construction",
                       "stage": 1, "color": "#637d92", "opacity": .68 if axis else .46,
                       "width": 1.4 if axis else 1.0, "line_type": "center" if axis else "visible"})

    draw("axis-OX", [(margin / 2, oy), (scene["width"] - margin / 2, oy)], axis=True)
    draw("axis-OZ", [(ox, oy), (ox, margin / 2)], axis=True)
    draw("axis-OY", [(ox, oy), (ox, oy + depth + margin / 3)], axis=True)
    draw("miter-45", [(ox, oy), (ox + depth + margin / 3, oy + depth + margin / 3)], axis=True)
    for label, at in (("X", (margin * .2, oy - 5)), ("O", (ox + 5, oy - 5)),
                      ("Z", (ox + 5, margin / 2)), ("Y", (ox - 14, oy + depth + margin / 3)),
                      ("45°", (ox + depth + margin / 3, oy + depth + margin / 3))):
        traces.append({"id": f"trace-label-{label}", "type": "text", "text": label, "at": at,
                       "layer": "construction", "stage": 1, "color": "#637d92", "size": 16})
    for view, target_paths in targets.items():
        seen = set()
        for index, (x, y) in enumerate(_feature_points(target_paths, scene["width"] * .012)):
            if view == "front":
                length = (x, _projector_start(paths["top"], 0, x, forward=False))
                height = (_projector_start(paths["left"], 1, y, forward=False), y)
                rays = (("length", [length, (x, y)]), ("height", [height, (x, y)]))
            elif view == "top":
                front = (x, _projector_start(paths["front"], 0, x, forward=True))
                elbow = (ox + y - oy, y)
                left = (elbow[0], _projector_start(paths["left"], 0, elbow[0], forward=True))
                rays = (("length", [front, (x, y)]), ("width", [left, elbow, (x, y)]))
            else:
                front = (_projector_start(paths["front"], 1, y, forward=True), y)
                elbow = (x, oy + x - ox)
                top = (_projector_start(paths["top"], 1, elbow[1], forward=True), elbow[1])
                rays = left_projectors(front, top, (x, y), elbow)
            for kind, points in rays:
                axis_value = x if kind == "length" or (kind == "width" and view == "left") else y
                if not any(kind == previous and abs(axis_value - coordinate) < 3
                           for previous, coordinate in seen):
                    draw(f"project-{view}-{kind}-{index}", points)
                    seen.add((kind, axis_value))
    scene["elements"][:0] = traces


def scene_from_shape(shape, centers=None, given_views=('front','top'), width=1440,
                     labels=False, iso_hidden=False, deflection=.1):
    from cad_projection import project_shape
    projections={v:project_shape(shape,v,deflection=deflection) for v in VIEWS}
    return compose_four_views(projections,centers=centers,given_views=given_views,
                              width=width,labels=labels,iso_hidden=iso_hidden)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--step',type=Path,help='Existing, already interpreted STEP model')
    source.add_argument('--example',choices=('ear-bracket',))
    p.add_argument('--out',type=Path,required=True,help='Output prefix without extension')
    p.add_argument('--formats',default='svg,png,pdf')
    p.add_argument('--width',type=float,default=1440)
    p.add_argument('--deflection',type=float,default=.1)
    p.add_argument('--labels',action='store_true')
    p.add_argument('--iso-hidden',action='store_true',help='Explicit transparent-style override')
    p.add_argument('--mode',choices=('full','construction','answer','exercise'),default='full')
    args=p.parse_args(argv)
    try:
        centers=None
        if args.example:
            from example_ear_model import build_model, centerlines
            shape=build_model()
            centers=centerlines()
        else:
            try:
                import cadquery as cq
            except ImportError as exc:
                raise RuntimeError('STEP import requires CadQuery and its OCP dependency') from exc
            objects=cq.importers.importStep(str(args.step)).vals()
            shape=objects[0] if len(objects)==1 else cq.Compound.makeCompound(objects)
        scene=scene_from_shape(shape,centers,width=args.width,labels=args.labels,
                               iso_hidden=args.iso_hidden,deflection=args.deflection)
        from render_scene import render
        paths=render(scene,args.out,mode=args.mode,
                     formats=tuple(s.strip() for s in args.formats.split(',')))
    except (ImportError,ValueError,RuntimeError,OSError) as exc:
        from runtime_support import cli_error
        p.exit(2,cli_error(exc,'cad'))
    for path in paths:
        print(path)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
