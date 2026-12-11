"""Tessellate an exact BRep for the offline teaching viewer; STEP stays exact.

The viewer mesh is a display approximation, never a source of projected answers.
Coordinates are not rescaled, so the mesh, STEP and drawing share world axes.
"""
from __future__ import annotations
import base64
import copy
import hashlib
import json
import math
from pathlib import Path


def mesh_from_shape(shape, deflection=None, angular_deflection=0.16):
    try:
        import cadquery as cq
    except ImportError as exc:
        raise RuntimeError("Offline model meshing requires CadQuery/OCP in the generation environment") from exc
    from OCP.BRep import BRep_Tool
    from OCP.BRepMesh import BRepMesh_IncrementalMesh
    from OCP.TopAbs import TopAbs_REVERSED
    from OCP.TopLoc import TopLoc_Location
    from OCP.GCPnts import GCPnts_QuasiUniformDeflection
    if not isinstance(shape, cq.Shape):
        shape = cq.Shape.cast(shape)
    if not shape.isValid() or not shape.Solids():
        raise ValueError('Viewer input must be a valid BRep solid')
    box=shape.BoundingBox()
    diagonal=math.hypot(box.xlen,box.ylen,box.zlen)
    tol=diagonal/1600 if deflection is None else float(deflection)
    if not math.isfinite(tol) or tol<=0 or not math.isfinite(angular_deflection) or angular_deflection<=0:
        raise ValueError('Tessellation tolerances must be positive and finite')
    BRepMesh_IncrementalMesh(shape.wrapped,tol,False,angular_deflection,True)
    positions=[];normals=[];edge_positions=[]
    faces=shape.Faces()
    for face in faces:
        location=TopLoc_Location()
        tri=BRep_Tool.Triangulation_s(face.wrapped,location)
        if tri is None:raise RuntimeError('A BRep face could not be triangulated')
        transform=location.Transformation()
        verts=[None]+[tuple(tri.Node(i).Transformed(transform).Coord()) for i in range(1,tri.NbNodes()+1)]
        sums=[[0.,0.,0.] for _ in verts]
        indices=[]
        reverse=face.wrapped.Orientation()==TopAbs_REVERSED
        for i in range(1,tri.NbTriangles()+1):
            a,b,c=tri.Triangle(i).Get()
            if reverse:b,c=c,b
            pa,pb,pc=verts[a],verts[b],verts[c]
            u=[pb[j]-pa[j] for j in range(3)];v=[pc[j]-pa[j] for j in range(3)]
            n=[u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]]
            if math.hypot(*n)<diagonal*diagonal*1e-16:continue
            indices.append((a,b,c))
            for k in (a,b,c):
                for j in range(3):sums[k][j]+=n[j]
        unit=[]
        for n in sums:
            length=math.hypot(*n)
            unit.append([x/length for x in n] if length else [0.,0.,1.])
        for ids in indices:
            for i in ids:
                positions.extend(verts[i]);normals.extend(unit[i])
    for edge in shape.Edges():
        if any(BRep_Tool.IsClosed_s(edge.wrapped,face.wrapped) for face in faces):
            continue  # Cylinder/sphere parameter seams are not physical edges.
        curve=edge._geomAdaptor();length=edge.Length()
        if length<diagonal*1e-10:continue
        sampler=GCPnts_QuasiUniformDeflection(curve,min(tol,length/24),curve.FirstParameter(),curve.LastParameter())
        if not sampler.IsDone():raise RuntimeError('Cannot sample BRep edge')
        pts=[tuple(sampler.Value(i).Coord()) for i in range(1,sampler.NbPoints()+1)]
        for a,b in zip(pts,pts[1:]):edge_positions.extend(a);edge_positions.extend(b)
    def rounded(values):return [round(float(x),7) for x in values]
    return {'version':1,'label':'同一实体的三维模型','positions':rounded(positions),'normals':rounded(normals),
            'edge_positions':rounded(edge_positions),'bounds':rounded([box.xmin,box.ymin,box.zmin,box.xmax,box.ymax,box.zmax]),
            'unit':'mm','triangle_count':len(positions)//9,'edge_segment_count':len(edge_positions)//6,
            'linear_deflection':tol,'angular_deflection':angular_deflection}


def attach_step_model(lesson, step_path, validation_path=None, deflection=None):
    """Attach the mesh and verified exact STEP bytes, preserving the given lesson.

    The caller is responsible for obtaining all drawing views from this same
    modeled shape. The report is verified against the exact attached bytes.
    """
    if __package__:
        from .step_export import read_step
    else:
        from step_export import read_step
    path=Path(step_path)
    report_path=Path(validation_path) if validation_path else path.with_suffix(path.suffix+'.validation.json')
    report=json.loads(report_path.read_text(encoding='utf-8'))
    data=path.read_bytes()
    if report.get('status')!='passed' or report.get('sha256')!=hashlib.sha256(data).hexdigest():
        raise ValueError('STEP attachment requires a passing validation report for these exact bytes')
    shape=read_step(path,backend='ocp')
    # read_step's public return is a native shape; keep this adapter explicit.
    if isinstance(shape,tuple):shape=shape[0]
    model=mesh_from_shape(shape,deflection)
    model['step_attachment']={'filename':path.name,'base64':base64.b64encode(data).decode('ascii'),
       'sha256':report['sha256'],'byte_count':len(data),'source_mode':report['source_mode'],
       'assumptions':report.get('assumptions',[]),'verification_status':'passed'}
    model['source_mode']=report['source_mode']
    result=copy.deepcopy(lesson);result['model3d']=model
    return result
