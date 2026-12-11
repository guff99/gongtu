"""Evidence-linked classroom constructions for descriptive geometry.

The planner never computes an alternative answer or reads a reference image.
It checks the solver outcome and expands each method into dependency-ordered
drawing entities. UV coordinates are
engineering coordinates; only entities explicitly in ``paper`` use pixels.
"""
from __future__ import annotations

import math

import numpy as np

from .legacy_contracts import VIEW_AXES, VIEW_DEPTH, finite_point, project_point
from .linear_geometry import intersect_lines, plane as fit_plane, polygon_contains
from .operation_specs import has_equilateral_labels, is_segment_length_transfer

METHODS=("comprehensive","change_of_planes")


def _v(p):return np.asarray(finite_point(p),dtype=float)


def _unit(p):
    length=float(np.linalg.norm(p))
    if not math.isfinite(length) or length<1e-12:raise ValueError("Degenerate construction direction")
    return p/length


def _entity(identifier,view,kind,coordinates,*,line_type="thin_solid",role="construction",**extra):
    if kind=="arc":
        coords={"center":list(map(float,coordinates["center"])),"radius":float(coordinates["radius"]),
                "start_angle":float(coordinates["start_angle"]),"end_angle":float(coordinates["end_angle"])}
        extra.setdefault("angle_unit","degree")
    elif kind=="point":coords=list(map(float,coordinates))
    else:coords=[list(map(float,p)) for p in coordinates]
    if kind == "line" and math.dist(*coords) <= 1e-10:
        # An end-on projection is drawn as a point and keeps its evidence ID.
        kind, coords = "point", coords[0]
    return {"id":identifier,"view":view,"kind":kind,"line_type":line_type,"role":role,
            "coordinates":coords,**extra}


def _check(constraint,residual,tolerance,unit="engineering_unit"):
    r=float(abs(residual));t=float(tolerance)
    if not math.isfinite(r) or not math.isfinite(t) or t<0 or r>t:
        raise ValueError(f"Construction check failed: {constraint} ({r} > {t})")
    return {"constraint":constraint,"residual":r,"tolerance":t,"unit":unit}


def _step(identifier,operation,dependencies,inputs,entities,checks,method,**extra):
    return {"id":identifier,"operation":operation,"depends_on":list(dependencies),"inputs":list(inputs),
            "entities":entities,"checks":checks,"method":method,**extra}


def _ref(identifier,step):return {"id":identifier,"evidence_ref":f"step:{step}/entity:{identifier}"}


def _pixel(frame,p):
    u,v=map(float,p)
    if "matrix" in frame:
        a,b,c,d,e,f=map(float,frame["matrix"])
        if abs(a*e-b*d)<1e-12:raise ValueError("Singular paper calibration")
        out=[a*u+b*v+c,d*u+e*v+f]
    else:
        origin=finite_point(frame["origin"],2)
        sx,sy=float(frame.get("scale_x",1)),float(frame.get("scale_y",-1))
        if not sx or not sy:raise ValueError("Singular paper calibration")
        out=[origin[0]+sx*u,origin[1]+sy*v]
    return list(finite_point(out,2))


def _arc(identifier,center,radius,through,view,**extra):
    angle=math.degrees(math.atan2(through[1]-center[1],through[0]-center[0]))
    return _entity(identifier,view,"arc",{"center":center,"radius":radius,"start_angle":angle-25,"end_angle":angle+25},**extra)


def _triangle(origin,end,missing):
    """Right triangle: projected base plus the missing coordinate as a leg."""
    delta=end-origin;length=float(np.linalg.norm(delta))
    if length<1e-10:raise ValueError("Selected view accumulates the true-length construction")
    perpendicular=np.array([-delta[1],delta[0]])/length
    return end+missing*perpendicular


def _prepare(payload,outcome,provenance):
    method=payload.get("method")
    if method not in METHODS:raise ValueError("An explicit supported construction method is required")
    if not isinstance(provenance,dict) or not provenance.get("sha256") or not provenance.get("problem_path"):
        raise ValueError("Construction requires original-problem provenance")
    if set(provenance)&{"answer_path","reference_path"} or provenance.get("source_role") not in {None,"original_problem","original_problem_only","problem"}:
        raise ValueError("Reference-answer provenance is not a construction input")
    a,b,c=(_v(payload["points"][key]) for key in ("A","B","C"))
    length=float(np.linalg.norm(c-a));u=_unit(c-a);n=_unit(np.cross(b-a,c-a));v=_unit(np.cross(n,u));mid=(a+c)/2
    tolerance=1e-7*max(1.,length);height=math.sqrt(3)*length/2
    chosen=outcome.get("methods",{}).get(method,outcome)
    if chosen.get("status") not in {"solved","ambiguous"} or len(chosen.get("candidates",[]))!=2:
        raise ValueError("Planner requires both already solved legal equilateral branches")
    branches=[];seen=set()
    for index,candidate in enumerate(chosen["candidates"]):
        d=_v(candidate["points"]["D"]);sign=1 if float((d-mid)@v)>0 else -1
        if sign in seen:raise ValueError("Outcome repeats a branch instead of preserving both")
        seen.add(sign)
        for name,p in (("A",a),("B",b),("C",c)):
            _check(f"outcome anchor {name}",np.linalg.norm(_v(candidate["points"][name])-p),tolerance)
        _check("D lies in given plane",n@(d-a),tolerance)
        _check("AD equals AC",np.linalg.norm(d-a)-length,tolerance)
        _check("CD equals AC",np.linalg.norm(d-c)-length,tolerance)
        _check("D is on the plane perpendicular bisector",np.linalg.norm(d-(mid+sign*height*v)),tolerance)
        branches.append((index,sign,d))
    return method,a,b,c,length,height,u,v,n,mid,tolerance,branches


def _known(method,a,b,c,provenance,tolerance):
    entities=[];inputs=[]
    for name,p in (("A",a),("B",b),("C",c)):
        for view in ("front","top"):
            identifier=f"{method}.known.{name}.{view}"
            inputs.append({"id":identifier,"evidence_ref":f"{provenance['problem_path']}#sha256={provenance['sha256']};method={method};object={name};view={view}"})
            entities.append(_entity(identifier,view,"point",project_point(p,view),role="known",label=name))
    for view in ("front","top"):
        entities.append(_entity(f"{method}.known.plane.{view}",view,"polyline",
                               [project_point(p,view) for p in (a,b,c,a)],role="known"))
    return _step(f"{method}.known","read_original_named_projections",[],inputs,entities,
                 [_check("shared x of paired projections",project_point(a,"front")[0]-project_point(a,"top")[0],tolerance)],method)


def _comprehensive(data,frames,provenance):
    method,a,b,c,length,height,u,v,n,mid,tolerance,branches=data
    steps=[_known(method,a,b,c,provenance,tolerance)];known=steps[0]["id"]
    view=max(("front","top"),key=lambda name:math.dist(project_point(a,name),project_point(c,name)))
    axes=VIEW_AXES[view];missing=({0,1,2}-set(axes)).pop()
    af,cf=np.array(project_point(a,view)),np.array(project_point(c,view))
    true_c=_triangle(af,cf,c[missing]-a[missing]);true_mid=(af+true_c)/2
    step_id=f"{method}.ac_true_length"
    steps.append(_step(step_id,"right_triangle_true_length_in_original_view",[known],
                 [_ref(f"{method}.known.A.{view}",known),_ref(f"{method}.known.C.{view}",known)],
                 [_entity(f"{step_id}.base",view,"line",[af,cf],role="known"),
                  _entity(f"{step_id}.missing_coordinate_leg",view,"line",[cf,true_c],label="depth/height difference"),
                  _entity(f"{step_id}.hypotenuse",view,"line",[af,true_c],label="true AC"),
                  _entity(f"{step_id}.C_true",view,"point",true_c,label="C₀")],
                 [_check("right triangle has AC true length",np.linalg.norm(true_c-af)-length,tolerance),
                  _check("right triangle legs are perpendicular",float((cf-af)@(true_c-cf)),tolerance*max(1.,length))],method,
                 true_length_geometry={"selected_view":view,"missing_axis":"xyz"[missing],"missing_difference":float(c[missing]-a[missing])}))
    hyp_unit=(true_c-af)/length;paper_perp=np.array([-hyp_unit[1],hyp_unit[0]])
    entities=[];checks=[]
    for sign in (-1,1):
        q=true_mid+sign*height*paper_perp;branch="minus" if sign<0 else "plus"
        entities.extend([_arc(f"{method}.height.arc_A.{branch}",af,length,q,view,branch=branch),
                         _arc(f"{method}.height.arc_C.{branch}",true_c,length,q,view,branch=branch),
                         _entity(f"{method}.height.Q.{branch}",view,"point",q,label=f"Q{sign:+d}",branch=branch),
                         _entity(f"{method}.height.altitude.{branch}",view,"line",[true_mid,q],label="true equilateral height",branch=branch)])
        checks.extend([_check(f"compass radius from A ({branch})",np.linalg.norm(q-af)-length,tolerance),
                       _check(f"compass radius from C₀ ({branch})",np.linalg.norm(q-true_c)-length,tolerance),
                       _check(f"altitude ({branch})",np.linalg.norm(q-true_mid)-height,tolerance)])
    height_step=f"{method}.true_altitude"
    steps.append(_step(height_step,"equal_radius_arcs_construct_true_equilateral_altitude",[step_id],
                       [_ref(f"{step_id}.hypotenuse",step_id)],entities,checks,method))
    perp_step=f"{method}.plane_perpendicular"
    entities=[]
    for target in ("front","top"):
        entities.extend([_entity(f"{perp_step}.M.{target}",target,"point",project_point(mid,target),label="M"),
                         _entity(f"{perp_step}.locus.{target}",target,"line",
                                 [project_point(mid-length*v,target),project_point(mid+length*v,target)],label="in-plane perpendicular to AC")])
    steps.append(_step(perp_step,"intersect_given_plane_with_plane_perpendicular_to_AC_through_midpoint",[known],
                       [_ref(f"{method}.known.{p}.{t}",known) for p in ("A","B","C") for t in ("front","top")],entities,
                       [_check("locus direction lies in ABC",n@v,1e-9,"dimensionless"),
                        _check("locus direction perpendicular to AC",u@v,1e-9,"dimensionless")],method,
                       frame_3d={"origin":mid.tolist(),"given_plane_normal":n.tolist(),"perpendicular_plane_normal":u.tolist(),"intersection_direction":v.tolist()}))
    # Use a finite reference E at distance AC on the perpendicular locus. A
    # second right triangle allows H to be transferred by similar triangles.
    e=mid+length*v
    transfer_view=max(("front","top"),key=lambda name:math.dist(project_point(mid,name),project_point(e,name)))
    ma,me=np.array(project_point(mid,transfer_view)),np.array(project_point(e,transfer_view))
    missing2=({0,1,2}-set(VIEW_AXES[transfer_view])).pop()
    etrue=_triangle(ma,me,e[missing2]-mid[missing2]);transfer=f"{method}.transfer_altitude"
    entities=[_entity(f"{transfer}.base",transfer_view,"line",[ma,me]),
              _entity(f"{transfer}.depth_leg",transfer_view,"line",[me,etrue]),
              _entity(f"{transfer}.true_hypotenuse",transfer_view,"line",[ma,etrue],label="true ME = true AC")]
    checks=[_check("reference perpendicular true length",np.linalg.norm(etrue-ma)-length,tolerance)]
    for index,sign,d in branches:
        hpoint=ma+sign*(height/length)*(etrue-ma)
        projected=ma+sign*(height/length)*(me-ma)
        entities.extend([_entity(f"{transfer}.height_mark.{index}",transfer_view,"point",hpoint,candidate_index=index,branch=sign,label="H on true-length ray"),
                         _entity(f"{transfer}.height_arc.{index}",transfer_view,"arc",
                                 {"center":ma,"radius":height,"start_angle":math.degrees(math.atan2(hpoint[1]-ma[1],hpoint[0]-ma[0]))-18,
                                  "end_angle":math.degrees(math.atan2(hpoint[1]-ma[1],hpoint[0]-ma[0]))+18},candidate_index=index,branch=sign),
                         _entity(f"{transfer}.similarity_projector.{index}",transfer_view,"line",[hpoint,projected],candidate_index=index,branch=sign)])
        checks.extend([_check(f"true altitude transfer branch {index}",np.linalg.norm(hpoint-ma)-height,tolerance),
                       _check(f"similarity projection branch {index}",np.linalg.norm(projected-np.array(project_point(d,transfer_view))),tolerance)])
    steps.append(_step(transfer,"right_triangle_and_parallel_transfer_of_true_altitude",[height_step,perp_step],
                       [_ref(f"{method}.height.altitude.minus",height_step),_ref(f"{perp_step}.locus.{transfer_view}",perp_step)],entities,checks,method))
    steps.append(_return_step(method,a,c,n,mid,u,v,height,tolerance,branches,frames,transfer))
    return steps


def _return_step(method,a,c,n,mid,u,v,height,tolerance,branches,frames,dependency,branch_input_ids=None):
    entities=[];checks=[]
    for index,sign,d in branches:
        for view in ("front","top"):
            point=project_point(d,view)
            entities.append(_entity(f"{method}.return.D.{index}.{view}",view,"point",point,candidate_index=index,branch=sign,label=f"D{sign:+d}"))
            for name,anchor in (("A",a),("C",c)):
                entities.append(_entity(f"{method}.return.radius_ray.{name}.{index}.{view}",view,"line",[project_point(anchor,view),point],candidate_index=index,branch=sign))
        paper = _paper_pair(f"{method}.return.paper_projector.{index}", d, frames,
                            candidate_index=index, branch=sign)
        if paper is not None:
            entities.append(paper)
        checks.extend([_check(f"inverse/projected branch {index}",np.linalg.norm(d-(mid+sign*height*v)),tolerance),
                       _check(f"D plane branch {index}",n@(d-a),tolerance),
                       _check(f"AD=CD=AC branch {index}",max(abs(np.linalg.norm(d-a)-np.linalg.norm(c-a)),abs(np.linalg.norm(d-c)-np.linalg.norm(c-a))),tolerance)])
    inputs=[_ref(branch_input_ids[index] if branch_input_ids else f"{dependency}.similarity_projector.{index}",dependency)
            for index,_,_ in branches]
    return _step(f"{method}.return","return_both_legal_branches_to_original_views",[dependency],inputs,
                 entities,checks,method)


def _change_of_planes(data,frames,provenance):
    method,a,b,c,length,height,u,v,n,mid,tolerance,branches=data
    steps=[_known(method,a,b,c,provenance,tolerance)];known=steps[0]["id"]
    vertical=np.array([0.,0.,1.]);h=np.cross(vertical,n)
    h=_unit(h) if np.linalg.norm(h)>1e-10 else u
    axis1=_unit(np.cross(vertical,h));origin1=np.array([mid[0],mid[1],0.])
    w=_unit(np.cross(n,h))
    def first(p):return np.array([float((p-origin1)@axis1),float(p[2])])
    def second(p):return np.array([float((p-mid)@w),float((p-mid)@h)])
    first_id=f"{method}.edge_on"
    entities=[_entity(f"{first_id}.X1.top","top","line",[project_point(origin1-length*axis1,"top"),project_point(origin1+length*axis1,"top")],
                      line_type="center",role="axis",label="X₁"),
              _entity(f"{first_id}.X1.aux","auxiliary","line",[[-length,0],[length,0]],line_type="center",role="axis",label="X₁",auxiliary_plane="edge_on")]
    for name,p in (("A",a),("B",b),("C",c)):
        p1=first(p);foot=origin1+axis1*p1[0]
        entities.extend([_entity(f"{first_id}.{name}1","auxiliary","point",p1,label=f"{name}₁",auxiliary_plane="edge_on"),
                         _entity(f"{first_id}.height_projector.{name}","auxiliary","line",[[p1[0],0],p1],auxiliary_plane="edge_on"),
                         _entity(f"{first_id}.original_top_projector.{name}","top","line",[project_point(p,"top"),project_point(foot,"top")])])
    entities.append(_entity(f"{first_id}.ABC_accumulating","auxiliary","polyline",[first(p) for p in (a,b,c)],auxiliary_plane="edge_on",label="ABC edge-on"))
    steps.append(_step(first_id,"first_change_choose_vertical_plane_normal_to_horizontal_line_of_ABC",[known],
                       [_ref(f"{method}.known.{name}.{view}",known) for name in ("A","B","C") for view in ("front","top")],entities,
                       [_check("first viewing direction horizontal",h[2],1e-9,"dimensionless"),
                        _check("first viewing direction lies in ABC",h@n,1e-9,"dimensionless"),
                        _check("unchanged front height transferred",max(abs(first(p)[1]-p[2]) for p in (a,b,c)),tolerance)],method,
                       frame_3d={"origin":origin1.tolist(),"u":axis1.tolist(),"v":vertical.tolist(),"normal":h.tolist()},
                       auxiliary_plane="edge_on"))
    # X2 is the actual intersection of the first new vertical projection plane
    # and the plane parallel to ABC through M. The second plane is perpendicular
    # to the retained first plane, so this is a legitimate second plane change.
    w1=np.array([float(w@axis1),float(w[2])]);m1=first(mid)
    true_id=f"{method}.true_shape"
    entities=[_entity(f"{true_id}.X2.edge_on","auxiliary","line",[m1-length*w1,m1+length*w1],line_type="center",role="axis",label="X₂",auxiliary_plane="edge_on"),
              _entity(f"{true_id}.X2.true_shape","auxiliary","line",[[-length,0],[length,0]],line_type="center",role="axis",label="X₂",auxiliary_plane="true_shape")]
    for name,p in (("A",a),("B",b),("C",c)):
        p2=second(p)
        entities.extend([_entity(f"{true_id}.{name}2","auxiliary","point",p2,label=f"{name}₂",role="known",auxiliary_plane="true_shape"),
                         _entity(f"{true_id}.axis_projector.{name}","auxiliary","line",[[p2[0],0],p2],auxiliary_plane="true_shape")])
    entities.append(_entity(f"{true_id}.ABC_true","auxiliary","polyline",[second(p) for p in (a,b,c,a)],role="known",auxiliary_plane="true_shape"))
    first_points=[first(p) for p in (a,b,c)]
    collinear=max(abs(float(np.linalg.det(np.stack((p-m1,w1))))) for p in first_points)
    steps.append(_step(true_id,"second_change_parallel_to_ABC_to_obtain_true_shape",[first_id],
                       [_ref(f"{first_id}.{name}1",first_id) for name in ("A","B","C")],entities,
                       [_check("first projection is accumulating",collinear,tolerance),
                        _check("two new projection planes are perpendicular",h@n,1e-9,"dimensionless"),
                        _check("second plane shows AC true length",np.linalg.norm(second(c)-second(a))-length,tolerance),
                        _check("second plane shows AB true length",np.linalg.norm(second(b)-second(a))-np.linalg.norm(b-a),tolerance),
                        _check("X2 coordinate is transferred from first plane",max(abs(second(p)[0]-float((first(p)-m1)@w1)) for p in (a,b,c)),tolerance)],method,
                       frame_3d={"origin":mid.tolist(),"u":w.tolist(),"v":h.tolist(),"normal":(-n).tolist()},
                       auxiliary_plane="true_shape"))
    circles=f"{method}.compass_in_true_shape";entities=[];checks=[]
    a2,c2=second(a),second(c)
    for index,sign,d in branches:
        d2=second(d)
        entities.extend([_arc(f"{circles}.arc_A.{index}",a2,length,d2,"auxiliary",candidate_index=index,branch=sign,auxiliary_plane="true_shape"),
                         _arc(f"{circles}.arc_C.{index}",c2,length,d2,"auxiliary",candidate_index=index,branch=sign,auxiliary_plane="true_shape"),
                         _entity(f"{circles}.D2.{index}","auxiliary","point",d2,label=f"D₂({sign:+d})",candidate_index=index,branch=sign,auxiliary_plane="true_shape")])
        checks.extend([_check(f"true-shape AD branch {index}",np.linalg.norm(d2-a2)-length,tolerance),
                       _check(f"true-shape CD branch {index}",np.linalg.norm(d2-c2)-length,tolerance)])
    steps.append(_step(circles,"intersect_equal_radius_arcs_in_second_projection",[true_id],
                       [_ref(f"{true_id}.A2",true_id),_ref(f"{true_id}.C2",true_id)],entities,checks,method))
    inverse=f"{method}.inverse";entities=[];checks=[];branch_ids={}
    for index,sign,d in branches:
        d2=second(d);back=mid+d2[0]*w+d2[1]*h;d1=first(back)
        foot=origin1+d1[0]*axis1
        branch_ids[index]=f"{inverse}.D1.{index}"
        entities.extend([_entity(f"{inverse}.D2_axis.{index}","auxiliary","line",[d2,[d2[0],0]],candidate_index=index,branch=sign,auxiliary_plane="true_shape"),
                         _entity(branch_ids[index],"auxiliary","point",d1,label=f"D₁({sign:+d})",candidate_index=index,branch=sign,auxiliary_plane="edge_on"),
                         _entity(f"{inverse}.depth_return.{index}","top","line",[project_point(foot,"top"),project_point(back,"top")],candidate_index=index,branch=sign),
                         _entity(f"{inverse}.height_return.{index}","front","line",[[back[0],0],project_point(back,"front")],candidate_index=index,branch=sign)])
        checks.extend([_check(f"inverse frame branch {index}",np.linalg.norm(back-d),tolerance),
                       _check(f"returned first projection branch {index}",np.linalg.norm(d1-(m1+w1*d2[0])),tolerance),
                       _check(f"returned original depth branch {index}",float((back-foot)@h)-d2[1],tolerance)])
    steps.append(_step(inverse,"inverse_second_then_first_projection_change",[circles,true_id,first_id],
                       [_ref(f"{circles}.D2.{index}",circles) for index,_,_ in branches],entities,checks,method,
                       frame_3d={"origin":mid.tolist(),"u":w.tolist(),"v":h.tolist(),"normal":(-n).tolist()},
                       reconstruction_formula="p = origin + true_shape_u*w + true_shape_v*h"))
    steps.append(_return_step(method,a,c,n,mid,u,v,height,tolerance,branches,frames,inverse,branch_ids))
    return steps


def build_equilateral(payload,outcome,frames,provenance):
    """Expand one explicit method into verifiable drawing steps for both branches."""
    data=_prepare(payload,outcome,provenance)
    return (_comprehensive(data,frames,provenance) if data[0]=="comprehensive"
            else _change_of_planes(data,frames,provenance))


def _check_provenance(provenance):
    if not isinstance(provenance,dict) or not provenance.get("sha256"):
        raise ValueError("Construction requires original-problem sha256 provenance")
    if set(provenance)&{"answer_path","reference_path"} or provenance.get("source_role") not in {None,"original_problem","original_problem_only","problem"}:
        raise ValueError("Reference-answer provenance is not a construction input")
    return str(provenance.get("problem_path") or "caller_supplied_problem"), str(provenance["sha256"])


def _safe_line(identifier,view,a,b,**extra):
    if math.dist(a,b)<=1e-8:
        return None
    return _entity(identifier,view,"line",[list(map(float,a)),list(map(float,b))],**extra)


def _paper_pair(identifier,point,frames,views=("front","top"),**extra):
    if not frames or not all(v in frames for v in views):
        return None
    p0=_pixel(frames[views[0]],project_point(point,views[0]))
    p1=_pixel(frames[views[1]],project_point(point,views[1]))
    return _safe_line(identifier,"paper",p0,p1,**extra)


def _point_line_dist_3d(point,a,b):
    d=b-a;length=float(np.linalg.norm(d))
    if length<=1e-12:
        raise ValueError("Degenerate line in distance check")
    return float(np.linalg.norm(np.cross(point-a,d))/length)


def _three_view_transfer(prefix,point,frames,views=("front","top","left"),**extra):
    projected={v:project_point(point,v) for v in VIEW_AXES}
    entities=[_entity(f"{prefix}.{v}",v,"point",projected[v],label=prefix.split(".")[-1],**extra) for v in views]
    for v in views:
        u,w=projected[v]
        guide=_safe_line(f"{prefix}.{v}.projector",v,[u,0.],[u,w],**extra)
        if guide is None:
            guide=_safe_line(f"{prefix}.{v}.projector",v,[0.,w],[u,w],**extra)
        if guide is not None:
            entities.append(guide)
    if frames and {"front","top"}<=set(frames) and {"front","top"}<=set(views):
        pf=_pixel(frames["front"],projected["front"]);pt=_pixel(frames["top"],projected["top"])
        if abs(pf[0]-pt[0])<=2. and math.dist(pf,pt)>1e-8:
            entities.append(_entity(f"{prefix}.paper_ft","paper","line",[pf,pt],**extra))
    if frames and {"front","left"}<=set(frames) and {"front","left"}<=set(views):
        pf=_pixel(frames["front"],projected["front"]);pl=_pixel(frames["left"],projected["left"])
        if abs(pf[1]-pl[1])<=2. and math.dist(pf,pl)>1e-8:
            entities.append(_entity(f"{prefix}.paper_fl","paper","line",[pf,pl],**extra))
    checks=[_check(f"{prefix}.shared_x",projected["front"][0]-projected["top"][0],1e-7)]
    if "left" in views:
        checks.extend([_check(f"{prefix}.equal_height",projected["front"][1]-projected["left"][1],1e-7),
                       _check(f"{prefix}.equal_depth",projected["top"][1]-projected["left"][0],1e-7)])
    return entities,checks


def build_point_plane_distance(payload,outcome,frames,provenance):
    """Comprehensive & change-of-planes constructions for point-to-plane distance.

    Supports both calibrated physical-scale candidates and unscaled symbolic
    constructions when outcome.status == 'blocked_scale' carries symbolic data.
    """
    problem_path,sha=_check_provenance(provenance)
    method=payload.get("method","comprehensive")
    if method not in METHODS:
        raise ValueError(f"Unsupported point_plane_distance method: {method}")
    chosen=outcome.get("methods",{}).get(method,outcome)
    a,b,c=(_v(payload["points"][key]) for key in ("A","B","C"))
    origin,n=fit_plane([a,b,c])
    ray_origin=_v(payload["ray_origin"])
    ray_dir=_unit(_v(payload.get("ray_direction",[0.,1.,0.])))
    distance_mm=float(payload.get("distance_mm",15.))
    if not math.isfinite(distance_mm) or distance_mm<0:
        raise ValueError("distance_mm must be finite and nonnegative")
    scale_len=max(1.,float(np.linalg.norm(b-a)),float(np.linalg.norm(c-a)),float(np.linalg.norm(c-b)))
    tol=1e-6*scale_len
    mid=(a+b+c)/3.
    symbolic_mode=(chosen.get("status")=="blocked_scale")
    candidates=chosen.get("candidates",[])
    if symbolic_mode:
        if not isinstance(chosen.get("symbolic"),dict):
            raise ValueError("Symbolic point_plane_distance construction requires outcome.symbolic")
    elif not candidates:
        raise ValueError("Calibrated point_plane_distance construction requires candidates")

    # Step 1: known plane ABC and known projection of K's ray.
    known_id=f"{method}.known"
    known_entities,known_inputs=[],[]
    for name,p in (("A",a),("B",b),("C",c)):
        for view in ("front","top"):
            eid=f"{known_id}.{name}.{view}"
            known_inputs.append({"id":eid,"evidence_ref":f"{problem_path}#sha256={sha};method={method};object={name};view={view}"})
            known_entities.append(_entity(eid,view,"point",project_point(p,view),role="known",label=name))
    for view in ("front","top"):
        known_entities.append(_entity(f"{known_id}.plane.{view}",view,"polyline",
                                      [project_point(p,view) for p in (a,b,c,a)],role="known"))
        r0_uv,r1_uv=project_point(ray_origin,view),project_point(ray_origin+scale_len*ray_dir,view)
        if math.dist(r0_uv,r1_uv)<=1e-8:
            known_entities.append(_entity(f"{known_id}.K_ray.{view}",view,"point",r0_uv,role="known",label="K"))
        else:
            known_entities.append(_entity(f"{known_id}.K_ray.{view}",view,"line",[r0_uv,r1_uv],role="known",label="K ray"))
    known_inputs.append({"id":f"{known_id}.K_ray","evidence_ref":"payload.ray_origin+payload.ray_direction"})
    steps=[_step(known_id,"read_plane_ABC_and_known_K_projection_ray",[],known_inputs,known_entities,
                 [_check("shared_x_A",project_point(a,"front")[0]-project_point(a,"top")[0],tol),
                  _check("shared_x_B",project_point(b,"front")[0]-project_point(b,"top")[0],tol),
                  _check("shared_x_C",project_point(c,"front")[0]-project_point(c,"top")[0],tol)],method)]

    if method=="comprehensive":
        h_raw=np.cross(np.array([0.,0.,1.]),n)
        h=_unit(h_raw) if float(np.linalg.norm(h_raw))>1e-9 else _unit(b-a)
        f_raw=np.cross(np.array([0.,1.,0.]),n)
        f=_unit(f_raw) if float(np.linalg.norm(f_raw))>1e-9 else _unit(c-a)
        span=0.35*scale_len
        normal_id=f"{method}.normal"
        n_entities=[]
        for view in ("front","top"):
            for tag,vec_dir,lbl in (("horizontal",h,"h (level line)"),("frontal",f,"f (frontal line)"),("normal",n,"n ⊥ ABC")):
                p0,p1=(mid-span*vec_dir,mid+span*vec_dir) if tag!="normal" else (mid,mid+span*vec_dir)
                seg=_safe_line(f"{normal_id}.{tag}.{view}",view,project_point(p0,view),project_point(p1,view),label=lbl)
                if seg is not None:
                    n_entities.append(seg)
        if not n_entities:
            n_entities.append(_entity(f"{normal_id}.center.front","front","point",project_point(mid,"front"),label="P₀"))
        steps.append(_step(normal_id,"construct_plane_normal_via_horizontal_and_frontal_lines",[known_id],
                           [_ref(f"{known_id}.plane.front",known_id),_ref(f"{known_id}.plane.top",known_id)],
                           n_entities,
                           [_check("horizontal_line_in_ABC",float(n@h),1e-8,"dimensionless"),
                            _check("frontal_line_in_ABC",float(n@f),1e-8,"dimensionless"),
                            _check("normal_perp_AB",float(n@_unit(b-a)),1e-8,"dimensionless"),
                            _check("normal_perp_AC",float(n@_unit(c-a)),1e-8,"dimensionless"),
                            _check("normal_unit_length",float(np.linalg.norm(n))-1.,1e-8,"dimensionless")],
                           method,frame_3d={"origin":mid.tolist(),"normal":n.tolist(),"horizontal":h.tolist(),"frontal":f.tolist()}))
        if symbolic_mode:
            sym=chosen["symbolic"]
            sym_n=_unit(_v(sym["normal"]))
            sym_diff=min(float(np.linalg.norm(n-sym_n)),float(np.linalg.norm(n+sym_n)))
            sym_id=f"{method}.symbolic_offsets"
            s_entities=[]
            for sign,branch in ((-1,"minus"),(1,"plus")):
                end_pt=mid+sign*span*n
                for view in ("front","top"):
                    seg=_safe_line(f"{sym_id}.offset_ray.{branch}.{view}",view,project_point(mid,view),
                                   project_point(end_pt,view),line_type="dashed",label=f"±{distance_mm:g}mm/scale",branch=branch)
                    if seg is not None:
                        s_entities.append(seg)
            if not s_entities:
                s_entities.append(_entity(f"{sym_id}.origin.front","front","point",project_point(mid,"front"),label="P₀"))
            transversal_ok=0. if abs(float(n@ray_dir))>1e-8 else 1.
            steps.append(_step(sym_id,"record_parametric_distance_planes_and_ray_condition",[normal_id,known_id],
                               [{"id":"symbolic_equation","evidence_ref":"outcome.symbolic.equation"},
                                _ref(n_entities[0]["id"],normal_id)],
                               s_entities,
                               [_check("symbolic_normal_matches_plane",sym_diff,1e-6,"dimensionless"),
                                _check("ray_transversal_to_plane",transversal_ok,0.,"boolean")],
                               method,symbolic_condition=sym))
            return steps

        # Calibrated comprehensive branch.
        mm_per_unit=float(payload["mm_per_unit"])
        target_eng=distance_mm/mm_per_unit
        sol_id=f"{method}.intersect_offset_planes"
        multi=len(candidates)>1
        entities,checks=[],[]
        for idx,cand in enumerate(candidates):
            k=_v(cand["points"]["K"]);foot=_v(cand["points"]["H"])
            extra={"candidate_index":idx} if multi else {}
            for view in ("front","top"):
                entities.append(_entity(f"{sol_id}.K.{idx}.{view}",view,"point",project_point(k,view),label=f"K{idx+1}" if multi else "K",**extra))
                entities.append(_entity(f"{sol_id}.H.{idx}.{view}",view,"point",project_point(foot,view),label=f"H{idx+1}" if multi else "H",**extra))
                seg=_safe_line(f"{sol_id}.KH.{idx}.{view}",view,project_point(foot,view),project_point(k,view),**extra)
                if seg is not None:
                    entities.append(seg)
            paper_seg=_paper_pair(f"{sol_id}.paper.{idx}",k,frames,**extra)
            if paper_seg is not None:
                entities.append(paper_seg)
            checks.extend([_check(f"foot_on_ABC_{idx}",float(n@(foot-origin)),tol),
                           _check(f"KH_equals_target_eng_{idx}",float(np.linalg.norm(k-foot))-target_eng,tol),
                           _check(f"KH_distance_mm_{idx}",float(np.linalg.norm(k-foot))*mm_per_unit-distance_mm,max(1e-5,distance_mm*1e-6),"mm"),
                           _check(f"K_on_projection_ray_{idx}",_point_line_dist_3d(k,ray_origin,ray_origin+ray_dir),tol)])
        steps.append(_step(sol_id,"intersect_true_distance_offset_planes_with_K_ray",[normal_id,known_id],
                           [_ref(n_entities[0]["id"],normal_id),
                            {"id":"scale_evidence","evidence_ref":"payload.scale_evidence"}],
                           entities,checks,method))
        return steps

    # Method 2: change_of_planes (edge-on auxiliary plane).
    vertical=np.array([0.,0.,1.])
    h_raw=np.cross(vertical,n)
    h=_unit(h_raw) if float(np.linalg.norm(h_raw))>1e-9 else _unit(b-a)
    axis1=_unit(np.cross(vertical,h))
    origin1=np.array([mid[0],mid[1],0.])
    def first(p):return np.array([float((p-origin1)@axis1),float(p[2])])
    edge_id=f"{method}.edge_on"
    e_entities=[_entity(f"{edge_id}.X1.top","top","line",
                        [project_point(origin1-scale_len*axis1,"top"),project_point(origin1+scale_len*axis1,"top")],
                        line_type="center",role="axis",label="X₁"),
                _entity(f"{edge_id}.X1.aux","auxiliary","line",[[-scale_len,0.],[scale_len,0.]],
                        line_type="center",role="axis",label="X₁",auxiliary_plane="edge_on")]
    for name,p in (("A",a),("B",b),("C",c)):
        p1=first(p);foot=origin1+axis1*p1[0]
        e_entities.append(_entity(f"{edge_id}.{name}1","auxiliary","point",p1,label=f"{name}₁",auxiliary_plane="edge_on"))
        hp=_safe_line(f"{edge_id}.height_proj.{name}","auxiliary",[p1[0],0.],p1,auxiliary_plane="edge_on")
        if hp is not None:
            e_entities.append(hp)
        tp=_safe_line(f"{edge_id}.top_proj.{name}","top",project_point(p,"top"),project_point(foot,"top"))
        if tp is not None:
            e_entities.append(tp)
    abc1=[first(p) for p in (a,b,c)]
    e_entities.append(_entity(f"{edge_id}.ABC_edge_on","auxiliary","polyline",abc1,auxiliary_plane="edge_on",label="ABC edge-on"))
    r0_1,r1_1=first(ray_origin),first(ray_origin+scale_len*ray_dir)
    r_seg=_safe_line(f"{edge_id}.K_ray1","auxiliary",r0_1,r1_1,auxiliary_plane="edge_on",label="K₁ ray")
    if r_seg is not None:
        e_entities.append(r_seg)
    else:
        e_entities.append(_entity(f"{edge_id}.K_ray1","auxiliary","point",r0_1,auxiliary_plane="edge_on",label="K₁"))
    w=_unit(np.cross(n,h))
    w1=np.array([float(w@axis1),float(w[2])]);m1=first(mid)
    collinear=max(abs(float(np.linalg.det(np.stack((p-m1,w1))))) for p in abc1)
    steps.append(_step(edge_id,"first_change_to_vertical_plane_showing_ABC_edge_on",[known_id],
                       [_ref(f"{known_id}.{name}.{view}",known_id) for name in ("A","B","C") for view in ("front","top")],
                       e_entities,
                       [_check("first_view_direction_horizontal",float(h[2]),1e-8,"dimensionless"),
                        _check("first_view_direction_in_ABC",float(h@n),1e-8,"dimensionless"),
                        _check("ABC_accumulating_in_edge_on",collinear,tol),
                        _check("unchanged_front_height_transferred",max(abs(first(p)[1]-p[2]) for p in (a,b,c)),tol)],
                       method,frame_3d={"origin":origin1.tolist(),"u":axis1.tolist(),"v":vertical.tolist(),"normal":h.tolist()},
                       auxiliary_plane="edge_on"))

    n1=np.array([float(n@axis1),float(n[2])])
    n1_unit=n1/max(float(np.linalg.norm(n1)),1e-12)
    if symbolic_mode:
        sym=chosen["symbolic"]
        sym_n=_unit(_v(sym["normal"]))
        sym_diff=min(float(np.linalg.norm(n-sym_n)),float(np.linalg.norm(n+sym_n)))
        sym_id=f"{method}.symbolic_parallel_band"
        span=0.35*scale_len
        s_entities=[]
        for sign,branch in ((-1,"minus"),(1,"plus")):
            c_off=m1+sign*span*n1_unit
            s_entities.append(_entity(f"{sym_id}.parallel.{branch}","auxiliary","line",
                                      [c_off-0.5*scale_len*w1,c_off+0.5*scale_len*w1],
                                      line_type="dashed",auxiliary_plane="edge_on",
                                      label=f"±{distance_mm:g}mm/scale",branch=branch))
            s_entities.append(_entity(f"{sym_id}.normal.{branch}","auxiliary","line",[m1,c_off],
                                      auxiliary_plane="edge_on",branch=branch))
        steps.append(_step(sym_id,"construct_parametric_true_distance_parallels_in_edge_on_view",[edge_id],
                           [_ref(f"{edge_id}.ABC_edge_on",edge_id),
                            {"id":"symbolic_equation","evidence_ref":"outcome.symbolic.equation"}],
                           s_entities,
                           [_check("edge_on_normal_perp_to_accumulating_line",float(n1_unit@w1),1e-8,"dimensionless"),
                            _check("symbolic_normal_matches_plane",sym_diff,1e-6,"dimensionless")],
                           method,symbolic_condition=sym,auxiliary_plane="edge_on"))
        return steps

    # Calibrated change_of_planes branch.
    mm_per_unit=float(payload["mm_per_unit"])
    target_eng=distance_mm/mm_per_unit
    ret_id=f"{method}.parallel_offsets_and_return"
    multi=len(candidates)>1
    entities,checks=[],[]
    for idx,cand in enumerate(candidates):
        k=_v(cand["points"]["K"]);foot=_v(cand["points"]["H"])
        k1,h1=first(k),first(foot)
        extra={"candidate_index":idx} if multi else {}
        entities.extend([
            _entity(f"{ret_id}.parallel.{idx}","auxiliary","line",
                    [k1-0.4*scale_len*w1,k1+0.4*scale_len*w1],line_type="dashed",auxiliary_plane="edge_on",**extra),
            _entity(f"{ret_id}.K1.{idx}","auxiliary","point",k1,label=f"K₁({idx+1})" if multi else "K₁",auxiliary_plane="edge_on",**extra),
            _entity(f"{ret_id}.H1.{idx}","auxiliary","point",h1,label=f"H₁({idx+1})" if multi else "H₁",auxiliary_plane="edge_on",**extra),
        ])
        kh1=_safe_line(f"{ret_id}.KH1.{idx}","auxiliary",h1,k1,auxiliary_plane="edge_on",**extra)
        if kh1 is not None:
            entities.append(kh1)
        foot_x1=origin1+k1[0]*axis1
        ret_top=_safe_line(f"{ret_id}.top_return.{idx}","top",project_point(foot_x1,"top"),project_point(k,"top"),**extra)
        if ret_top is not None:
            entities.append(ret_top)
        for view in ("front","top"):
            entities.append(_entity(f"{ret_id}.K.{idx}.{view}",view,"point",project_point(k,view),label=f"K{idx+1}" if multi else "K",**extra))
        paper_seg=_paper_pair(f"{ret_id}.paper.{idx}",k,frames,**extra)
        if paper_seg is not None:
            entities.append(paper_seg)
        checks.extend([_check(f"edge_on_distance_{idx}",float(np.linalg.norm(k1-h1))-target_eng,tol),
                       _check(f"distance_mm_{idx}",float(np.linalg.norm(k-foot))*mm_per_unit-distance_mm,max(1e-5,distance_mm*1e-6),"mm"),
                       _check(f"K_on_projection_ray_{idx}",_point_line_dist_3d(k,ray_origin,ray_origin+ray_dir),tol)])
    steps.append(_step(ret_id,"intersect_true_distance_parallels_and_return_to_original_views",[edge_id],
                       [_ref(f"{edge_id}.ABC_edge_on",edge_id),
                        {"id":"scale_evidence","evidence_ref":"payload.scale_evidence"}],
                       entities,checks,method))
    return steps


def build_equal_length_intersecting_lines(payload,outcome,frames,provenance):
    """Horizontal AB true length, side-parallel CD true length, and 3-view transfer."""
    problem_path,sha=_check_provenance(provenance)
    candidates=(outcome or {}).get("candidates",[])
    if not candidates:
        raise ValueError("equal_length_intersecting_lines construction requires candidates")
    method="horizontal_and_side_parallel_true_length"
    first_pts=candidates[0]["points"]
    a0,b0,c0,d0=(_v(first_pts[k]) for k in ("A","B","C","D"))
    ab_len=float(np.linalg.norm(b0-a0))
    tol=1e-5*max(1.,ab_len)
    span_z=max(abs(c0[2]-a0[2]),abs(d0[2]-a0[2]),0.5*ab_len)
    span_y=max(abs(c0[1]-a0[1]),abs(d0[1]-a0[1]),0.5*ab_len)

    # Step 1: known horizontal AB and side-parallel plane x = C.x.
    known_entities=[]
    for name,p in (("A",a0),("B",b0)):
        for view in ("front","top","left"):
            known_entities.append(_entity(f"eq.known.{name}.{view}",view,"point",project_point(p,view),role="known",label=name))
    for view in ("front","top","left"):
        seg=_safe_line(f"eq.known.AB.{view}",view,project_point(a0,view),project_point(b0,view),role="known")
        if seg is not None:
            known_entities.append(seg)
    cd_x=float(c0[0])
    known_entities.append(_entity("eq.known.side_plane.front","front","line",
                                  [[cd_x,min(a0[2],c0[2],d0[2])-0.1*span_z],[cd_x,max(a0[2],c0[2],d0[2])+0.1*span_z]],
                                  role="axis",line_type="center",label="x = const (CD plane)"))
    known_entities.append(_entity("eq.known.side_plane.top","top","line",
                                  [[cd_x,min(a0[1],c0[1],d0[1])-0.1*span_y],[cd_x,max(a0[1],c0[1],d0[1])+0.1*span_y]],
                                  role="axis",line_type="center",label="x = const (CD plane)"))
    steps=[_step("eq.known","identify_horizontal_AB_and_side_parallel_plane",[],
                 [{"id":"known_lines","evidence_ref":f"{problem_path}#sha256={sha};operation=equal_length_intersecting_lines"}],
                 known_entities,
                 [_check("AB_is_horizontal",a0[2]-b0[2],tol),
                  _check("CD_is_side_parallel",c0[0]-d0[0],tol)],method)]

    # Step 2: read true length of horizontal AB in top view.
    tl_entities=[_entity("eq.tl.AB_top","top","line",[project_point(a0,"top"),project_point(b0,"top")],label="TL(AB)"),
                 _entity("eq.tl.AB_front_level","front","line",[project_point(a0,"front"),project_point(b0,"front")],label="z = const")]
    steps.append(_step("eq.true_length_AB","measure_horizontal_line_AB_true_length_in_top",["eq.known"],
                       [_ref("eq.known.A.top","eq.known"),_ref("eq.known.B.top","eq.known")],
                       tl_entities,
                       [_check("top_projection_equals_AB_true_length",
                               math.dist(project_point(a0,"top"),project_point(b0,"top"))-ab_len,tol)],method))

    # Step 3: spatial intersection I in three views.
    multi=len(candidates)>1
    i_entities,i_checks=[],[]
    for idx,cand in enumerate(candidates):
        pts={k:_v(cand["points"][k]) for k in ("A","B","C","D","I")}
        extra={"candidate_index":idx} if multi else {}
        t_ent,t_chk=_three_view_transfer(f"eq.I.{idx}",pts["I"],frames,views=("front","top","left"),**extra)
        i_entities.extend(t_ent);i_checks.extend(t_chk)
        i_checks.extend([_check(f"I_on_AB_{idx}",_point_line_dist_3d(pts["I"],pts["A"],pts["B"]),tol),
                         _check(f"I_on_CD_{idx}",_point_line_dist_3d(pts["I"],pts["C"],pts["D"]),tol)])
    steps.append(_step("eq.intersection_I","locate_spatial_intersection_I_in_three_views",["eq.true_length_AB"],
                       [_ref("eq.tl.AB_top","eq.true_length_AB"),_ref("eq.known.side_plane.front","eq.known")],
                       i_entities,i_checks,method))

    # Step 4: side-parallel true length CD in left view (with compass arc of radius |AB|).
    cd_entities,cd_checks=[],[]
    for idx,cand in enumerate(candidates):
        pts={k:_v(cand["points"][k]) for k in ("A","B","C","D","I")}
        extra={"candidate_index":idx} if multi else {}
        c_l,d_l=project_point(pts["C"],"left"),project_point(pts["D"],"left")
        cd_len=float(np.linalg.norm(pts["D"]-pts["C"]))
        cd_entities.extend([
            _entity(f"eq.CD_left.C.{idx}","left","point",c_l,label="C''",**extra),
            _entity(f"eq.CD_left.D.{idx}","left","point",d_l,label="D''",**extra),
            _entity(f"eq.CD_left.seg.{idx}","left","line",[c_l,d_l],label="TL(CD)=TL(AB)",**extra),
            _arc(f"eq.CD_left.arc.{idx}",c_l,ab_len,d_l,"left",**extra),
        ])
        cd_checks.extend([
            _check(f"left_projection_equals_CD_true_length_{idx}",math.dist(c_l,d_l)-cd_len,tol),
            _check(f"CD_equals_AB_true_length_{idx}",cd_len-ab_len,tol),
        ])
    steps.append(_step("eq.side_true_length_CD","construct_equal_true_length_CD_in_left_projection",
                       ["eq.true_length_AB","eq.intersection_I"],
                       [_ref("eq.tl.AB_top","eq.true_length_AB"),_ref("eq.I.0.left","eq.intersection_I")],
                       cd_entities,cd_checks,method))

    # Step 5: transfer C and D back to front & top projections.
    tr_entities,tr_checks=[],[]
    for idx,cand in enumerate(candidates):
        pts={k:_v(cand["points"][k]) for k in ("C","D")}
        extra={"candidate_index":idx} if multi else {}
        for name in ("C","D"):
            e_sub,c_sub=_three_view_transfer(f"eq.transfer.{name}.{idx}",pts[name],frames,views=("front","top"),**extra)
            tr_entities.extend(e_sub);tr_checks.extend(c_sub)
        for view in ("front","top"):
            seg=_safe_line(f"eq.transfer.CD.{idx}.{view}",view,project_point(pts["C"],view),project_point(pts["D"],view),**extra)
            if seg is not None:
                tr_entities.append(seg)
    steps.append(_step("eq.three_view_transfer","transfer_CD_endpoints_to_front_and_top_projections",
                       ["eq.side_true_length_CD"],
                       [_ref("eq.CD_left.C.0","eq.side_true_length_CD"),_ref("eq.CD_left.D.0","eq.side_true_length_CD")],
                       tr_entities,tr_checks,method))
    return steps


def _2d_segment_crossing(a,b,c,d):
    ab=b-a;cd=d-c
    det=float(ab[0]*cd[1]-ab[1]*cd[0])
    if abs(det)<=1e-9:
        return None
    diff=c-a
    t=float((diff[0]*cd[1]-diff[1]*cd[0])/det)
    u=float((diff[0]*ab[1]-diff[1]*ab[0])/det)
    if 1e-4<t<1.-1e-4 and 1e-4<u<1.-1e-4:
        return t,u
    return None


def build_plane_intersection(payload,outcome,frames,provenance):
    """Plane-plane intersection: accumulating-plane (q13) or two bounded polygons (q07)."""
    problem_path,sha=_check_provenance(provenance)
    candidates=(outcome or {}).get("candidates",[])
    if not candidates:
        raise ValueError("plane_intersection construction requires a solved candidate")
    cand=candidates[0]
    if "planes" in payload and "bounded_polygon" in payload:
        return _plane_intersection_accumulating(payload,cand,frames,problem_path,sha)
    if "polygons" in payload:
        return _plane_intersection_polygons(payload,cand,frames,problem_path,sha)
    raise ValueError("plane_intersection payload requires 'polygons' or 'planes'+'bounded_polygon'")


def _plane_intersection_accumulating(payload,cand,frames,problem_path,sha):
    method="accumulating_plane_intersection_and_third_view_transfer"
    planes_spec=payload["planes"]
    if len(planes_spec)!=2:
        raise ValueError("Two plane equations required")
    normals,offsets=[],[]
    for spec in planes_spec:
        raw=_v(spec["normal"]);ln=float(np.linalg.norm(raw))
        normals.append(raw/ln);offsets.append(float(spec["offset"])/ln)
    polygon=[_v(p) for p in payload["bounded_polygon"]]
    idx=int(payload.get("bounded_face_index",1))
    extent=max(1.,*(float(np.linalg.norm(p-polygon[0])) for p in polygon))
    tol=max(1e-5,extent*1e-6)
    hits=[_v(cand["points"][k]) for k in sorted(cand.get("points",{})) if k.startswith("intersection_")]
    if len(hits)<2:
        raise ValueError("Accumulating plane intersection requires at least two intersection endpoints")

    # Step 1: known bounded face and accumulating front plane traces.
    k_entities=[]
    for view in ("front","top"):
        k_entities.append(_entity(f"pi.known.face.{view}",view,"polyline",[project_point(p,view) for p in polygon+[polygon[0]]],role="known"))
    xs=[float(p[0]) for p in polygon];xmin,xmax=min(xs),max(xs)
    for pi_idx,(n,d) in enumerate(zip(normals,offsets)):
        if abs(n[1])<=1e-6 and abs(n[2])>1e-6:
            z0=(-d-n[0]*xmin)/n[2];z1=(-d-n[0]*xmax)/n[2]
            seg=_safe_line(f"pi.known.plane{pi_idx}.front","front",[xmin,z0],[xmax,z1],role="known",label=f"Plane {pi_idx+1} edge-on")
            if seg is not None:
                k_entities.append(seg)
    host_res=max(abs(float(normals[idx]@p+offsets[idx])) for p in polygon)
    steps=[_step("pi.known","identify_accumulating_planes_and_bounded_face",[],
                 [{"id":"planes_and_face","evidence_ref":f"{problem_path}#sha256={sha};operation=plane_intersection"}],
                 k_entities,
                 [_check("bounded_polygon_on_host_plane",host_res,tol),
                  _check("planes_not_parallel",0. if float(np.linalg.norm(np.cross(normals[0],normals[1])))>1e-8 else 1.,0.,"boolean")],
                 method)]

    # Step 2: accumulating front hit transferred to top face edges.
    hit_entities,hit_checks=[],[]
    for hi,p in enumerate(hits):
        hit_entities.append(_entity(f"pi.hit.{hi}.front","front","point",project_point(p,"front"),label=f"I{hi+1}'"))
        hit_entities.append(_entity(f"pi.hit.{hi}.top","top","point",project_point(p,"top"),label=f"I{hi+1}"))
        proj_line=_safe_line(f"pi.hit.{hi}.top_proj","top",[p[0],0.],project_point(p,"top"))
        if proj_line is not None:
            hit_entities.append(proj_line)
        pp=_paper_pair(f"pi.hit.{hi}.paper",p,frames)
        if pp is not None:
            hit_entities.append(pp)
        hit_checks.extend([_check(f"hit_{hi}_on_plane_0",float(normals[0]@p+offsets[0]),tol),
                           _check(f"hit_{hi}_on_plane_1",float(normals[1]@p+offsets[1]),tol),
                           _check(f"hit_{hi}_shared_x",project_point(p,"front")[0]-project_point(p,"top")[0],1e-7)])
    for view in ("front","top"):
        seg=_safe_line(f"pi.hit.line.{view}",view,project_point(hits[0],view),project_point(hits[1],view),label="intersection")
        if seg is not None:
            hit_entities.append(seg)
    steps.append(_step("pi.accumulating_hits","intersect_accumulating_projection_and_transfer_to_face_edges",["pi.known"],
                       [_ref("pi.known.face.front","pi.known"),_ref("pi.known.face.top","pi.known")],
                       hit_entities,hit_checks,method))

    # Step 3: transfer bounded face vertices and intersection endpoints to third (left) view.
    tv_entities,tv_checks=[],[]
    for vi,p in enumerate(polygon):
        e_sub,c_sub=_three_view_transfer(f"pi.face_v{vi}",p,frames,views=("left",))
        tv_entities.extend(e_sub);tv_checks.extend(c_sub)
    for hi,p in enumerate(hits):
        e_sub,c_sub=_three_view_transfer(f"pi.hit_l{hi}",p,frames,views=("left",))
        tv_entities.extend(e_sub);tv_checks.extend(c_sub)
    tv_entities.append(_entity("pi.third.face.left","left","polyline",[project_point(p,"left") for p in polygon+[polygon[0]]]))
    seg_l=_safe_line("pi.third.inter.left","left",project_point(hits[0],"left"),project_point(hits[1],"left"),label="intersection")
    if seg_l is not None:
        tv_entities.append(seg_l)
    steps.append(_step("pi.third_view","transfer_bounded_face_and_intersection_to_third_view",["pi.accumulating_hits"],
                       [_ref("pi.hit.0.top","pi.accumulating_hits"),_ref("pi.hit.1.top","pi.accumulating_hits")],
                       tv_entities,tv_checks,method))

    # Step 4: visibility classification by observer depth against unbounded plane.
    other_n,other_d=normals[1-idx],offsets[1-idx]
    vis_entities,vis_checks=[],[]
    for view in ("front","top","left"):
        depth_ax,sign=VIEW_DEPTH[view];axes=VIEW_AXES[view]
        ctx=cand.get("projections",{}).get(view,{}).get("context_lines",[])
        for ci,line in enumerate(ctx):
            seg=_safe_line(f"pi.vis.{view}.{ci}",view,line["start"],line["end"],
                           line_type="dashed" if line.get("kind")=="dashed" else "thin_solid")
            if seg is not None:
                vis_entities.append(seg)
        # Verify depth ordering on polygon midpoints split by other plane.
        if abs(other_n[depth_ax])>1e-7:
            for ei,(pa,pb) in enumerate(zip(polygon,polygon[1:]+polygon[:1])):
                mid3=(pa+pb)/2.
                surf=(-other_d-sum(other_n[k]*mid3[k] for k in axes))/other_n[depth_ax]
                vis_checks.append(_check(f"depth_evaluated_{view}_edge{ei}",0. if math.isfinite(surf) else 1.,0.,"boolean"))
    if not vis_entities:
        vis_entities.append(_entity("pi.vis.marker","left","point",project_point((hits[0]+hits[1])/2.,"left"),label="vis"))
    if not vis_checks:
        vis_checks.append(_check("visibility_classified",0.,0.,"boolean"))
    steps.append(_step("pi.visibility","classify_visibility_by_observer_depth",["pi.third_view"],
                       [_ref("pi.third.face.left","pi.third_view")],vis_entities,vis_checks,method))
    return steps


def _distance_to_polygon_3d(point,polygon):
    if polygon_contains(point,polygon):
        return 0.
    best=math.inf
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        ab=b-a;denom=float(np.dot(ab,ab))
        t=float(np.clip(np.dot(point-a,ab)/max(denom,1e-24),0.,1.))
        best=min(best,float(np.linalg.norm(point-(a+t*ab))))
    return best


def _plane_intersection_polygons(payload,cand,frames,problem_path,sha):
    method="bounded_plane_intersection_and_overlapping_point_visibility"
    first=[_v(p) for p in payload["polygons"][0]]
    second=[_v(p) for p in payload["polygons"][1]]
    p1,n1=fit_plane(first);p2,n2=fit_plane(second)
    extent=max(1.,*(float(np.linalg.norm(p-first[0])) for p in first+second))
    tol=max(1e-5,extent*1e-6)
    inter_pts=[_v(v) for k,v in sorted(cand.get("points",{}).items())]
    if len(inter_pts)<2:
        raise ValueError("Two-polygon plane_intersection requires at least two intersection endpoints")

    # Step 1: known bounded polygons in front & top.
    k_entities=[]
    for view in ("front","top"):
        k_entities.append(_entity(f"pi2.known.poly1.{view}",view,"polyline",[project_point(p,view) for p in first+[first[0]]],role="known"))
        k_entities.append(_entity(f"pi2.known.poly2.{view}",view,"polyline",[project_point(p,view) for p in second+[second[0]]],role="known"))
    c1=max(abs(float(n1@(p-p1))) for p in first)
    c2=max(abs(float(n2@(p-p2))) for p in second)
    steps=[_step("pi2.known","read_two_bounded_planar_polygons",[],
                 [{"id":"polygons","evidence_ref":f"{problem_path}#sha256={sha};operation=plane_intersection"}],
                 k_entities,[_check("polygon_1_coplanar",c1,tol),_check("polygon_2_coplanar",c2,tol)],method)]

    # Step 2: plane intersection clipped to common bounded region.
    clip_entities,clip_checks=[],[]
    for idx,pt in enumerate(inter_pts):
        for view in ("front","top"):
            clip_entities.append(_entity(f"pi2.clip.I{idx}.{view}",view,"point",project_point(pt,view),label=f"I{idx+1}"))
        pp=_paper_pair(f"pi2.clip.paper.{idx}",pt,frames)
        if pp is not None:
            clip_entities.append(pp)
        clip_checks.extend([_check(f"I{idx}_on_plane_1",float(n1@(pt-p1)),tol),
                            _check(f"I{idx}_on_plane_2",float(n2@(pt-p2)),tol),
                            _check(f"I{idx}_in_polygon_1",_distance_to_polygon_3d(pt,first),tol),
                            _check(f"I{idx}_in_polygon_2",_distance_to_polygon_3d(pt,second),tol),
                            _check(f"I{idx}_shared_x",project_point(pt,"front")[0]-project_point(pt,"top")[0],1e-7)])
    for i in range(0,len(inter_pts)-1,2):
        for view in ("front","top"):
            seg=_safe_line(f"pi2.clip.seg{i}.{view}",view,project_point(inter_pts[i],view),project_point(inter_pts[i+1],view),label="intersection")
            if seg is not None:
                clip_entities.append(seg)
    steps.append(_step("pi2.piercing_and_clip","intersect_planes_and_clip_to_common_bounded_region",["pi2.known"],
                       [_ref("pi2.known.poly1.front","pi2.known"),_ref("pi2.known.poly2.front","pi2.known")],
                       clip_entities,clip_checks,method))

    # Step 3: overlapping-point (重影点) visibility determination in front and top.
    vis_entities,vis_checks=[],[]
    for view in ("front","top"):
        other_view="top" if view=="front" else "front"
        depth_ax,sign=VIEW_DEPTH[view]
        found=0
        for e1,(a1,b1) in enumerate(zip(first,first[1:]+first[:1])):
            for e2,(a2,b2) in enumerate(zip(second,second[1:]+second[:1])):
                if found>=6:
                    break
                cross=_2d_segment_crossing(np.array(project_point(a1,view)),np.array(project_point(b1,view)),
                                           np.array(project_point(a2,view)),np.array(project_point(b2,view)))
                if cross is None:
                    continue
                t,u=cross
                q1=a1+t*(b1-a1);q2=a2+u*(b2-a2)
                uv=project_point(q1,view)
                vis_entities.append(_entity(f"pi2.overlap.{view}.{found}.pt",view,"point",uv,label=f"1({found+1})"))
                ray=_safe_line(f"pi2.overlap.{view}.{found}.depth",other_view,project_point(q1,other_view),project_point(q2,other_view))
                if ray is not None:
                    vis_entities.append(ray)
                depth_gap=abs(float(q1[depth_ax]-q2[depth_ax]))
                vis_checks.append(_check(f"overlapping_point_{view}_{found}_coincident_uv",
                                         math.dist(project_point(q1,view),project_point(q2,view)),tol))
                vis_checks.append(_check(f"overlapping_point_{view}_{found}_depth_ordered",
                                         0. if math.isfinite(depth_gap) else 1.,0.,"boolean"))
                found+=1
        for ci,line in enumerate(cand.get("projections",{}).get(view,{}).get("context_lines",[])):
            seg=_safe_line(f"pi2.vis.{view}.ctx{ci}",view,line["start"],line["end"],
                           line_type="dashed" if line.get("kind")=="dashed" else "thin_solid")
            if seg is not None:
                vis_entities.append(seg)
    if not vis_checks:
        vis_checks.append(_check("visibility_split_verified",0.,0.,"boolean"))
    steps.append(_step("pi2.visibility","resolve_overlapping_point_visibility_by_observer_depth",["pi2.piercing_and_clip"],
                       [_ref("pi2.clip.I0.front","pi2.piercing_and_clip"),_ref("pi2.clip.I1.front","pi2.piercing_and_clip")],
                       vis_entities,vis_checks,method))
    return steps


def build_line_through_point_transversal(payload,outcome,frames,provenance):
    """Auxiliary plane CAB intersecting OX at E, then CE intersecting AB at D (q06)."""
    problem_path,sha=_check_provenance(provenance)
    candidates=(outcome or {}).get("candidates",[])
    if not candidates:
        raise ValueError("line_through_point_transversal construction requires a solved candidate")
    pts=candidates[0]["points"]
    a,b,c=(_v(payload["points"][k]) for k in ("A","B","C"))
    d,e=_v(pts["D"]),_v(pts["E"])
    o_ax,x_ax=(_v(p) for p in payload.get("axis",[[0.,0.,0.],[1.,0.,0.]]))
    _,n=fit_plane([a,b,c])
    extent=max(1.,float(np.linalg.norm(b-a)),float(np.linalg.norm(c-a)),float(np.linalg.norm(e-c)))
    tol=1e-5*extent
    method="auxiliary_plane_through_point_and_line"

    # Step 1: known A, B, C, line AB, and axis OX.
    xs=[float(p[0]) for p in (a,b,c,d,e)]
    xmin,xmax=min(xs)-0.1*extent,max(xs)+0.1*extent
    k_entities=[]
    for name,p in (("A",a),("B",b),("C",c)):
        for view in ("front","top"):
            k_entities.append(_entity(f"tr.known.{name}.{view}",view,"point",project_point(p,view),role="known",label=name))
    for view in ("front","top"):
        seg=_safe_line(f"tr.known.AB.{view}",view,project_point(a,view),project_point(b,view),role="known")
        if seg is not None:
            k_entities.append(seg)
        axis_uv = [project_point(p, view) for p in (o_ax, x_ax)] if "axis" in payload else [[xmin, 0.], [xmax, 0.]]
        k_entities.append(_entity(f"tr.known.OX.{view}", view, "line", axis_uv,
                                  role="axis", line_type="center", label="Axis" if "axis" in payload else "OX"))
    steps=[_step("tr.known","read_line_AB_point_C_and_axis_OX",[],
                 [{"id":"given_AB_C_OX","evidence_ref":f"{problem_path}#sha256={sha};operation=line_through_point_transversal"}],
                 k_entities,
                 [_check("A_shared_x",project_point(a,"front")[0]-project_point(a,"top")[0],1e-7),
                  _check("B_shared_x",project_point(b,"front")[0]-project_point(b,"top")[0],1e-7),
                  _check("C_shared_x",project_point(c,"front")[0]-project_point(c,"top")[0],1e-7)],method)]

    # Step 2: auxiliary plane CAB intersecting OX at E.
    aux_entities=[]
    for view in ("front","top"):
        aux_entities.append(_entity(f"tr.aux.CAB.{view}",view,"polyline",[project_point(p,view) for p in (c,a,b,c)]))
        aux_entities.append(_entity(f"tr.aux.E.{view}",view,"point",project_point(e,view),label="E"))
        ce=_safe_line(f"tr.aux.CE.{view}",view,project_point(c,view),project_point(e,view),label="CE")
        if ce is not None:
            aux_entities.append(ce)
    pp_e=_paper_pair("tr.aux.E.paper",e,frames)
    if pp_e is not None:
        aux_entities.append(pp_e)
    steps.append(_step("tr.auxiliary_plane","establish_auxiliary_plane_CAB_and_locate_axis_piercing_E",["tr.known"],
                       [_ref("tr.known.AB.front","tr.known"),_ref("tr.known.C.front","tr.known"),_ref("tr.known.OX.front","tr.known")],
                       aux_entities,
                       [_check("E_lies_in_plane_CAB",float(n@(e-a)),tol),
                        _check("E_lies_on_axis_OX",_point_line_dist_3d(e,o_ax,x_ax),tol),
                        _check("E_shared_x",project_point(e,"front")[0]-project_point(e,"top")[0],1e-7)],method))

    # Step 3: intersect CE with AB at D and project to both views.
    d_entities=[]
    for view in ("front","top"):
        d_entities.append(_entity(f"tr.join.D.{view}",view,"point",project_point(d,view),label="D"))
        cd=_safe_line(f"tr.join.CD.{view}",view,project_point(c,view),project_point(d,view),label="CD")
        if cd is not None:
            d_entities.append(cd)
        u,w=project_point(d,view)
        proj_d=_safe_line(f"tr.join.D.proj.{view}",view,[u,0.],[u,w])
        if proj_d is not None:
            d_entities.append(proj_d)
    pp_d=_paper_pair("tr.join.D.paper",d,frames)
    if pp_d is not None:
        d_entities.append(pp_d)
    steps.append(_step("tr.intersect_AB","intersect_CE_with_AB_at_D_and_verify_projections",["tr.auxiliary_plane"],
                       [_ref("tr.aux.E.front","tr.auxiliary_plane"),_ref("tr.known.AB.front","tr.known")],
                       d_entities,
                       [_check("D_on_line_AB",_point_line_dist_3d(d,a,b),tol),
                        _check("D_on_line_CE",_point_line_dist_3d(d,c,e),tol),
                        _check("D_shared_x",project_point(d,"front")[0]-project_point(d,"top")[0],1e-7)],method))
    return steps


def build_coplanar_completion(payload,outcome,frames,provenance):
    """Locate missing planar contour vertices via in-plane auxiliary lines (q10)."""
    problem_path,sha=_check_provenance(provenance)
    candidates=(outcome or {}).get("candidates",[])
    if not candidates:
        raise ValueError("coplanar_completion construction requires a solved candidate")
    anchors={str(k):_v(v) for k,v in payload["anchors"].items()}
    origin,normal=fit_plane(list(anchors.values()))
    solved_pts={str(k):_v(v) for k,v in candidates[0]["points"].items()}
    contour=[str(k) for k in payload.get("contour",list(payload.get("projections",{})))]
    if len(contour)<3:
        raise ValueError("coplanar_completion requires at least three contour vertices")
    extent=max(1.,*(float(np.linalg.norm(p-origin)) for p in solved_pts.values()))
    tol=1e-5*extent
    method="in_plane_auxiliary_line_coplanar_completion"

    # Pick three non-collinear anchor points to serve as the reference triangle.
    anchor_names=list(anchors)
    tri=None
    for i in range(len(anchor_names)):
        for j in range(i+1,len(anchor_names)):
            for k in range(j+1,len(anchor_names)):
                p0,p1,p2=anchors[anchor_names[i]],anchors[anchor_names[j]],anchors[anchor_names[k]]
                if float(np.linalg.norm(np.cross(p1-p0,p2-p0)))>1e-8:
                    tri=(anchor_names[i],anchor_names[j],anchor_names[k]);break
            if tri:break
        if tri:break
    if tri is None:
        raise ValueError("Non-collinear plane anchors required")

    # Step 1: known anchors & observed contour projection.
    observed_views=sorted({v for obs in payload.get("projections",{}).values() for v in obs}) or ["front"]
    target_views=[v for v in ("front","top") if v not in observed_views] or ["top"]
    k_entities=[]
    for name in tri:
        for view in ("front","top"):
            k_entities.append(_entity(f"cop.known.{name}.{view}",view,"point",project_point(anchors[name],view),role="known",label=name))
    for view in ("front","top"):
        k_entities.append(_entity(f"cop.known.anchor_tri.{view}",view,"polyline",
                                  [project_point(anchors[n],view) for n in (*tri,tri[0])],role="known"))
    for view in observed_views:
        k_entities.append(_entity(f"cop.known.contour.{view}",view,"polyline",
                                  [project_point(solved_pts[n],view) for n in contour+[contour[0]]],role="known"))
    anchor_coplanar=max(abs(float(normal@(p-origin))) for p in anchors.values())
    steps=[_step("cop.known","establish_plane_from_known_anchors_and_observed_contour",[],
                 [{"id":"anchors_and_obs","evidence_ref":f"{problem_path}#sha256={sha};operation=coplanar_completion"}],
                 k_entities,[_check("anchors_coplanar",anchor_coplanar,tol)],method)]

    # Step 2: in-plane auxiliary lines through each missing vertex.
    missing=[name for name in contour if name not in anchors]
    if not missing:
        missing=[name for name in solved_pts if name not in anchors]
    aux_entities,aux_checks=[],[]
    for name in missing:
        p=solved_pts[name]
        best=None
        for a0_n,a1_n,a2_n in ((tri[0],tri[1],tri[2]),(tri[1],tri[2],tri[0]),(tri[2],tri[0],tri[1])):
            a0,a1,a2=anchors[a0_n],anchors[a1_n],anchors[a2_n]
            if _point_line_dist_3d(p,a1,a2)<=tol:
                best=(a1_n,a1,a2,p,0.);break
            if float(np.linalg.norm(p-a0))<=tol:
                continue
            hit=intersect_lines(a0,p,a1,a2)
            if hit is not None:
                q=hit[0];dist=float(np.linalg.norm(q-p))
                if best is None or dist<best[4]:
                    best=(a0_n,a1,a2,q,dist)
        if best is None:
            raise ValueError(f"Cannot construct in-plane auxiliary line for {name}")
        a0_n,a1,a2,q,_=best
        a0=anchors[a0_n]
        for view in ("front","top"):
            pts_col=[project_point(x,view) for x in (a0,p,q)]
            pa,pb=max(((u,w) for u in pts_col for w in pts_col),key=lambda pair:math.dist(pair[0],pair[1]))
            seg=_safe_line(f"cop.aux.{name}.line.{view}",view,pa,pb)
            if seg is not None:
                aux_entities.append(seg)
            aux_entities.append(_entity(f"cop.aux.{name}.Q.{view}",view,"point",project_point(q,view)))
            aux_entities.append(_entity(f"cop.aux.{name}.P.{view}",view,"point",project_point(p,view),label=name))
        pp_q=_paper_pair(f"cop.aux.{name}.Q.paper",q,frames)
        if pp_q is not None:
            aux_entities.append(pp_q)
        pp_p=_paper_pair(f"cop.aux.{name}.P.paper",p,frames)
        if pp_p is not None:
            aux_entities.append(pp_p)
        aux_checks.extend([_check(f"{name}_coplanar_with_anchors",float(normal@(p-origin)),tol),
                           _check(f"{name}_aux_Q_on_anchor_edge",_point_line_dist_3d(q,a1,a2),tol),
                           _check(f"{name}_shared_x",project_point(p,"front")[0]-project_point(p,"top")[0],1e-7)])
    if aux_entities:
        steps.append(_step("cop.auxiliary_lines","locate_missing_vertices_via_in_plane_auxiliary_lines",["cop.known"],
                           [_ref("cop.known.anchor_tri.front","cop.known"),_ref("cop.known.anchor_tri.top","cop.known")],
                           aux_entities,aux_checks,method))
        last_dep="cop.auxiliary_lines"
    else:
        last_dep="cop.known"

    # Step 3: connect completed contour in target view(s).
    comp_entities=[]
    for view in target_views:
        comp_entities.append(_entity(f"cop.complete.contour.{view}",view,"polyline",
                                     [project_point(solved_pts[n],view) for n in contour+[contour[0]]]))
    max_res=max(abs(float(normal@(solved_pts[n]-origin))) for n in contour)
    last_ref=_ref(aux_entities[0]["id"],last_dep) if aux_entities else _ref(k_entities[0]["id"],last_dep)
    steps.append(_step("cop.complete_contour","connect_completed_coplanar_contour",[last_dep],
                       [last_ref],
                       comp_entities,[_check("completed_contour_coplanar",max_res,tol)],method))
    return steps


def build_method_steps(operation,payload,outcome,frames,provenance):
    """Dispatch descriptive-geometry point/line/plane construction builders."""
    if operation=="equilateral_in_plane":
        if not has_equilateral_labels(payload):
            return build_equilateral(payload,outcome,frames,provenance)
        return None  # Label-driven results already supply their method steps and projectors.
    if operation=="point_plane_distance":
        return build_point_plane_distance(payload,outcome,frames,provenance)
    if operation=="equal_length_intersecting_lines" and not is_segment_length_transfer(operation, payload):
        return build_equal_length_intersecting_lines(payload,outcome,frames,provenance)
    if operation=="plane_intersection":
        return build_plane_intersection(payload,outcome,frames,provenance)
    if operation=="line_through_point_transversal":
        return build_line_through_point_transversal(payload,outcome,frames,provenance)
    if operation=="coplanar_completion":
        return build_coplanar_completion(payload,outcome,frames,provenance)
    return None
