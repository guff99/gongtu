"""Compose a plain black three-view drawing with a lower-right isometric view.

Input curves are already projected, with model units and Y up. This module
lays out views; it never infers a solid from a photograph.
"""
import argparse
import math
from pathlib import Path

VIEWS = ('front', 'left', 'top', 'iso')


def compose_four_views(projections, centers=None, given_views=('front','top'),
                       width=1440, labels=False, iso_hidden=False):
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
    frames={
        'front':(front_x,baseline,scale),
        'top':(front_x,lower_top+scale*t[3],scale),
        'left':(left_x,baseline,scale),
        'iso':(iso_x,iso_y,iso_scale),
    }
    scene=dict(version=1,title='三视图与轴测线框图',width=width,
               height=lower_top+max(scale*(t[3]-t[1]),iso_scale*(i[3]-i[1]))+margin,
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
