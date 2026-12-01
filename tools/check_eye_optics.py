"""Independent standard-library corneal ray tracer. All internal lengths are millimetres."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct


ROOT = Path(__file__).resolve().parents[1]


def plus(a, b):
    return tuple(x+y for x, y in zip(a, b))


def minus(a, b):
    return tuple(x-y for x, y in zip(a, b))


def times(a, scale):
    return tuple(x*scale for x in a)


def dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def length(a):
    return math.sqrt(dot(a, a))


def unit(a):
    return times(a, 1/length(a))


def smooth(t):
    t = min(1, max(0, t))
    return t*t*(3-2*t)


def refract(incident, toward_incident_medium, n0, n1):
    """Tangential optical momentum is conserved; pick the normal branch entering the next medium."""
    n = unit(toward_incident_medium)
    c = dot(incident, n)
    if c > 1e-10:
        return None
    tangential = times(minus(incident, times(n, c)), n0/n1)
    squared = dot(tangential, tangential)
    if squared > 1:
        return None
    return unit(minus(tangential, times(n, math.sqrt(max(0, 1-squared)))))


def sphere_near(origin, direction, center, radius):
    # Geometric closest approach followed by the forward intersections of the chord.
    relative = minus(center, origin)
    along = dot(relative, direction)
    perpendicular = minus(relative, times(direction, along))
    chord = radius**2 - dot(perpendicular, perpendicular)
    if chord < 0:
        return None
    half = math.sqrt(chord)
    for distance in (along-half, along+half):
        if distance > 1e-8:
            return plus(origin, times(direction, distance))
    return None


class Eye:
    def __init__(self, spec):
        self.spec = spec
        self.front = times(spec["corneaFrontCenter"], 1000)
        self.back = times(spec["corneaBackCenter"], 1000)
        self.front_r, self.back_r = spec["corneaFrontRadius"]*1000, spec["corneaBackRadius"]*1000
        self.apex = self.front[2]+self.front_r
        self.base_z = spec["irisPlaneZ"]*1000
        self.iris_r, self.pupil_r = spec["irisRadius"]*1000, spec["pupilRadius"]*1000
        self.cornea_n, self.water_n = spec["corneaIor"], spec["aqueousIor"]
        self.sag = spec.get("irisPeripheralSag", 0)*1000
        self.sag_start = spec.get("irisSagStartFraction", .76)

    def surface_z(self, x, y, height=0):
        r = math.hypot(x, y)/self.iris_r
        fraction = (r-self.sag_start)/(1-self.sag_start)
        return self.base_z + height - self.sag*smooth(fraction)

    def back_z(self, r):
        return self.back[2]+math.sqrt(self.back_r**2-r**2)

    def path(self, degree, screen_x, screen_y=0):
        # Screen origin is the projected anterior apex. An observer at +angle looks from +X,+Z.
        theta = math.radians(degree)
        observer = (math.sin(theta), 0, math.cos(theta))
        right = (math.cos(theta), 0, -math.sin(theta))
        point = plus((0,screen_y,self.apex), times(right, screen_x))
        origin, incident = plus(point, times(observer, 50)), times(observer, -1)
        front = sphere_near(origin, incident, self.front, self.front_r)
        if front is None or math.hypot(*front[:2]) > self.iris_r+1e-7 or front[2] < self.front[2]:
            return None, "outside_anterior_cap"
        cornea = refract(incident, minus(front,self.front), 1, self.cornea_n)
        if cornea is None:
            return None,"invalid_first_refraction"
        back = sphere_near(front, cornea, self.back, self.back_r)
        if back is None or math.hypot(*back[:2]) > self.iris_r+1e-7 or back[2] < self.back[2]:
            return None, "outside_posterior_cap"
        water = refract(cornea, minus(back,self.back), self.cornea_n, self.water_n)
        if water is None or water[2] >= -1e-5:
            return None, "no_forward_aqueous_ray"
        return (front, back, incident, cornea, water), "ok"

    def hit(self, path, height=0):
        _, back, _, _, water = path
        def signed(t):
            x,y,z = plus(back,times(water,t))
            return z-self.surface_z(x,y,height)
        if signed(0) < -1e-8:
            return None, "iris_in_front_of_posterior_surface"
        far = (self.base_z - self.sag + height - .005 - back[2]) / water[2]
        if far < 0 or signed(far)>0:
            return None, "unbracketed_iris"
        # Step forward to the first bracket before independent bisection.
        low, high = 0, far
        for j in range(1, 33):
            trial = j*far/32
            if signed(trial) <= 0:
                high = trial
                break
            low = trial
        for _ in range(36):
            mid = (low+high)/2
            if signed(mid)>0:
                low = mid
            else:
                high = mid
        return plus(back,times(water,(low+high)/2)), "ok"

    def trace(self, degree, screen_x, screen_y=0):
        path, reason = self.path(degree, screen_x,screen_y)
        return self.hit(path) if path else (None, reason)

    def screen_for_iris_x(self, degree, target):
        last = None
        for j in range(121):
            s = self.iris_r * (-1.6 + 3.2*j/120)
            hit, _ = self.trace(degree,s)
            if hit is None:
                last = None
                continue
            f = hit[0]-target
            if last and f*last[1] <= 0:
                a,b = last[0],s
                for _ in range(34):
                    mid=(a+b)/2
                    hit,_=self.trace(degree,mid)
                    if hit is None:
                        return None
                    if (hit[0]-target)*last[1]>0:
                        a=mid
                    else:
                        b=mid
                return (a+b)/2
            last=s,f
        return None


def horizon_test(eye, degree):
    reasons, accepted, old_budget, revised_budget = {},0,0,0
    reference_hit_error, revised_march_error = 0,0
    for k in range(-15,16):
        for h in range(-15,16):
            x,y = k*eye.iris_r/14, h*eye.iris_r/14
            path,why=eye.path(degree,x,y)
            if path is None:
                reasons[why]=reasons.get(why,0)+1
                continue
            hit,why=eye.hit(path,-.22)
            if hit is None:
                reasons[why]=reasons.get(why,0)+1
                continue
            if math.hypot(*hit[:2]) > eye.iris_r:
                continue
            accepted+=1
            back, direction=path[1],path[4]
            near = max(0,(eye.base_z+.40-back[2])/direction[2])
            revised_stride=(.80+eye.sag)/(64*-direction[2])
            def f(t):
                p=plus(back,times(direction,t))
                return p[2]-eye.surface_z(p[0],p[1],-.22)
            old_budget += int(f(near)>=-1e-7 and f(near+48*.018)<=0)
            if f(near)>=-1e-7:
                for j in range(1,65):
                    hi=near+j*revised_stride
                    if f(hi)>0:
                        continue
                    lo=hi-revised_stride
                    for _ in range(5):
                        mid=(lo+hi)/2
                        if f(mid)>0:
                            lo=mid
                        else:
                            hi=mid
                    revised_budget+=1
                    revised_march_error=max(revised_march_error,length(minus(plus(back,times(direction,hi)),hit)))
                    break
            reference_hit_error=max(reference_hit_error,abs(hit[2]-eye.surface_z(*hit[:2],-.22)))
    return dict(raysReachingRequestedIris=accepted,oldFixed48x18MicronBrackets=old_budget,
                revised64DepthStrideBrackets=revised_budget,revisedWorstMarchVsIndependentRootMm=revised_march_error,
                traceSignedSurfaceErrorMm=reference_hit_error,
                rejected=reasons)


def visible_window(eye, degree, x_at_vertical=None):
    """Projected section of reachable iris tissue, including its pupil aperture."""
    def inside(s):
        hit,_=eye.trace(degree,s) if x_at_vertical is None else eye.trace(degree,x_at_vertical,s)
        return hit is not None and math.hypot(*hit[:2]) <= eye.iris_r+1e-7
    extent=eye.iris_r*2
    left,right=None,None
    for j in range(1,161):
        a,b=extent*(-1+(j-1)/80),extent*(-1+j/80)
        l,r=inside(a),inside(b)
        if l==r:
            continue
        for _ in range(28):
            mid=(a+b)/2
            if inside(mid)==l:
                a=mid
            else:
                b=mid
        if r:
            left=(a+b)/2 if left is None else left
        else:
            right=(a+b)/2
    return right-left if right is not None and left is not None else None


def pupil_vertical_chord(eye, degree, center_screen):
    low,high=0,eye.iris_r
    for _ in range(35):
        y=(low+high)/2
        hit,_=eye.trace(degree,center_screen,y)
        if hit is None or math.hypot(*hit[:2]) > eye.pupil_r:
            high=y
        else:
            low=y
    return low+high


def reversibility(eye):
    error,snell,lines=0,0,0
    def tangent(ray,n):
        return minus(ray,times(n,dot(ray,n)))
    for angle in (-45,-30,0,30,45):
        for s in (-3,-1,0,1,3):
            path,_=eye.path(angle,s)
            if path is None:
                continue
            front,back,i,c,w=path
            nf,nb=unit(minus(front,eye.front)),unit(minus(back,eye.back))
            rc=refract(times(w,-1),times(nb,-1),eye.water_n,eye.cornea_n)
            ri=refract(rc,times(nf,-1),eye.cornea_n,1)
            error=max(error,length(plus(ri,i)))
            snell=max(snell,length(minus(tangent(i,nf),times(tangent(c,nf),eye.cornea_n))),
                       length(minus(times(tangent(c,nb),eye.cornea_n),times(tangent(w,nb),eye.water_n))))
            lines+=1
    return dict(rays=lines,maxTangentialOpticalMomentumError=snell,maxReversedDirectionVectorError=error)


def sample_optics(eye):
    axial,_=eye.path(0,0); hit,_=eye.hit(axial)
    axial_deg=math.degrees(math.acos(min(1,max(-1,dot(axial[2],axial[4])))))
    tiny=eye.screen_for_iris_x(0,.01)/.01
    tiny_angle=.15
    virtual=eye.screen_for_iris_x(tiny_angle,0)/math.sin(math.radians(tiny_angle))
    optics={}
    for angle in (-45,-30,0,30,45):
        center=eye.screen_for_iris_x(angle,0)
        lo=eye.screen_for_iris_x(angle,-eye.pupil_r)
        hi=eye.screen_for_iris_x(angle,eye.pupil_r)
        p,_=eye.trace(angle,0)
        free=-math.tan(math.radians(angle))*(eye.apex-eye.base_z)
        optics[str(angle)]=dict(centerRayScreenMm=center,pupilLeftScreenMm=lo,pupilRightScreenMm=hi,
            pupilSilhouetteHorizontalMidpointMm=(hi+lo)*.5 if hi is not None and lo is not None else None,
            apparentHorizontalPupilMm=hi-lo if hi is not None and lo is not None else None,
            apparentVerticalPupilChordAtCenterRayMm=pupil_vertical_chord(eye,angle,center),
            samePupilWithoutCorneaMm=2*eye.pupil_r*math.cos(math.radians(angle)),apexRayIrisXMm=p[0] if p else None,
            apexRayWithoutRefractionXMm=free,changeOfApexRayIrisXMm=p[0]-free if p else None,
            apertureLimitedVisibleIrisHorizontalMm=visible_window(eye,angle),
            apertureLimitedVisibleIrisVerticalChordAtCenterRayMm=visible_window(eye,angle,center))
    dilation={}
    for fraction in eye.spec.get("pupilMorphRange",[-.6,1])+[0]:
        r=eye.pupil_r+1000*fraction*eye.spec["pupilRadiusDelta"]
        s=eye.screen_for_iris_x(0,r)
        dilation[str(fraction)]=dict(anatomicalDiameterMm=2*r,apparentDiameterMm=2*s if s is not None else None)
    iris_edge=eye.screen_for_iris_x(0,eye.iris_r)
    tol=1e-5
    rows=[(eye.iris_r*i/2000,eye.back_z(eye.iris_r*i/2000)-eye.surface_z(eye.iris_r*i/2000,0)) for i in range(2001)]
    boundary=next((r for r,clearance in rows if clearance < -tol),None)
    physical_edge=max((r for r,c in rows if c>=0),default=0)
    front_apex_gap=eye.apex-(eye.back[2]+eye.back_r)
    f0=((eye.cornea_n-1)/(eye.cornea_n+1))**2
    return dict(axisDeflectionDegrees=axial_deg,axisHitMm=list(hit),centralThicknessMm=front_apex_gap,
                normalIncidenceReflectance=f0,paraxialMagnification=tiny,paraxialEntrancePupilDepthFromFrontApexMm=virtual,
                anatomicalIrisDiameterMm=2*eye.iris_r,visibleProjectedCornealCapDiameterFrontalMm=2*eye.iris_r,
                opticalIrisEdgeDiameterIfVisibleMm=2*iris_edge if iris_edge is not None else None,
                diagnostic="A null optical iris-edge diameter means its anatomical edge is outside the ray-traced finite window; the limbus remains a separate visible boundary.",
                minimumBackToBaseIrisClearanceMm=min(c for _,c in rows),clearanceAtGeometricLimbusMm=rows[-1][1],
                firstBaseIrisIntersectionRadiusMm=boundary,outermostNonpenetratingBaseRadiusMm=physical_edge,
                peripheralSurfaceSagMm=eye.sag,sagBeginsAtRadiusFraction=eye.sag_start,
                tiltedViews=optics,frontalPupilDiameterAcrossControls=dilation,
                snellAndReverseChecks=reversibility(eye),
                conservativeLowHeightRayChecks={str(a):horizon_test(eye,a) for a in (0,30,60,75)})


def rotate_axis(p, axis, theta):
    x,y,z=p
    c,s=math.cos(theta),math.sin(theta)
    return (x,c*y-s*z,s*y+c*z) if axis=="x" else (c*x+s*z,y,-s*x+c*z)


def gaze_alignment(eye):
    results={}
    for mode,horizontal,vertical in (("half outward",.5,0),("outward and up",1,1),("typical small mixed",.2,.15)):
        errors=[]
        for r in (0,eye.iris_r*.5,eye.iris_r):
            for j in range(20):
                a=j*2*math.pi/20
                p=(r*math.cos(a),r*math.sin(a),eye.front[2]+math.sqrt(eye.front_r**2-r**2))
                # Existing GLB uses a linear sum of two unit-weight rotation deltas.
                additive=plus(p,plus(times(minus(rotate_axis(p,"y",.34),p),horizontal),
                                     times(minus(rotate_axis(p,"x",-.29),p),vertical)))
                # Three Euler XYZ produces Rx Ry at z=0.
                rigid=rotate_axis(rotate_axis(p,"y",.335*horizontal),"x",-.285*vertical)
                errors.append(length(minus(additive,rigid)))
        results[mode]=dict(maxPositionDisagreementMm=max(errors),rmsMm=math.sqrt(sum(i*i for i in errors)/len(errors)))
    return results


def actual_geometry(asset, specs):
    # Only read metadata and POSITION accessors of the four selected ocular primitives.
    with asset.open("rb") as stream:
        stream.seek(12)
        size, _ = struct.unpack("<I4s",stream.read(8))
        doc=json.loads(stream.read(size))
        binary_at=28+size
        def points(name):
            mid=next(n["mesh"] for n in doc["nodes"] if n.get("name")==name)
            primitive=doc["meshes"][mid]["primitives"][0]
            accessor=doc["accessors"][primitive["attributes"]["POSITION"]]
            view=doc["bufferViews"][accessor["bufferView"]]
            if accessor["componentType"]!=5126 or accessor["type"]!="VEC3":
                raise ValueError("Expected floating-point eye geometry")
            step=view.get("byteStride",12)
            stream.seek(binary_at+view.get("byteOffset",0)+accessor.get("byteOffset",0))
            data=stream.read((accessor["count"]-1)*step+12)
            return [struct.unpack_from("<3f",data,i*step) for i in range(accessor["count"])]
        result={}
        for side,spec in specs.items():
            eye=Eye(spec); center=spec["center"]
            local=lambda p:times(minus(p,center),1000)
            cornea=[local(p) for p in points(spec["meshNames"]["cornea"])]
            iris=[local(p) for p in points(spec["meshNames"]["iris"])]
            radii=[math.hypot(q[0],q[1]) for q in iris]
            errors=[min(abs(length(minus(q,eye.front))-eye.front_r),
                        abs(length(minus(q,eye.back))-eye.back_r)) for q in cornea]
            clearances=[eye.back_z(r)-p[2] for r,p in zip(radii,iris)]
            def f32(value):
                return struct.unpack("<f",struct.pack("<f",value))[0]
            rigid={}
            for label, pitch, yaw in (("half outward",0,.17),("full outward and upward",-.29,.34),("smaller mixed",-.0435,.068)):
                sign=1 if side=="Left" else -1
                # Three's YXZ Euler with z=0 applies local Rx first, then Ry. Write the same
                # posed world coordinates in float32; take the inverse in the optical frame.
                worst=0
                for q in cornea[::17]:
                    transformed=rotate_axis(rotate_axis(q,"x",pitch),"y",sign*yaw)
                    stored=[f32(x*.001+c) for x,c in zip(transformed,center)]
                    recovered=rotate_axis(rotate_axis(local(stored),"y",-sign*yaw),"x",-pitch)
                    worst=max(worst,length(minus(recovered,q)))
                rigid[label]=worst
            result[side]=dict(corneaVertices=len(cornea),irisVertices=len(iris),
                    measuredIrisOpeningRadiusMm=min(radii),measuredIrisOuterRadiusMm=max(radii),
                    corneaVertexMaxDistanceToOneOfTwoDeclaredSpheresMm=max(errors),
                    minIrisBehindPosteriorCorneaMm=min(clearances),
                    irisVerticesInsideCornealLayer=sum(v < -.001 for v in clearances),
                    rigidYXZRoundTripFloat32MaxMm=rigid)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata",type=Path,default=ROOT/"assets/detail/metadata.json")
    parser.add_argument("--shader",type=Path,default=ROOT/"web/eye-optics.js")
    parser.add_argument("--asset",type=Path,default=ROOT/"assets/detailed-actor.glb")
    parser.add_argument("--out",type=Path,default=ROOT/"evidence/detail-eye-optics.json")
    args=parser.parse_args()
    metadata=json.loads(args.metadata.read_text(encoding="utf8")); eyes=metadata["geometryEyes"]
    keys=("corneaFrontCenter","corneaBackCenter","corneaFrontRadius","corneaBackRadius","irisPlaneZ",
          "irisRadius","pupilRadius","pupilRadiusDelta","corneaIor","aqueousIor","irisPeripheralSag","irisSagStartFraction")
    for key in keys:
        if eyes["Left"].get(key)!=eyes["Right"].get(key):
            raise ValueError("Left/right optical geometry differs; evaluate each eye independently")
    optical=Eye(eyes["Left"]); results=sample_optics(optical); oblique=results["tiltedViews"]
    if results["axisDeflectionDegrees"]>1e-5 or not 1 < results["paraxialMagnification"] < 1.5:
        raise AssertionError("Impossible on-axis ray or entrance-pupil magnification")
    if abs(oblique["30"]["centerRayScreenMm"]+oblique["-30"]["centerRayScreenMm"])>1e-5:
        raise AssertionError("Mirrored viewing angles must produce mirrored horizontal pupil offsets")
    shader=args.shader.read_bytes()
    actual=actual_geometry(args.asset, eyes)
    with args.asset.open("rb") as file:
        asset_hash=hashlib.file_digest(file,"sha256").hexdigest()
    report=dict(schema="actor.eye-optics.reference.v1",units="millimetres unless otherwise specified",
        geometrySource=str(args.metadata.relative_to(ROOT)),geometrySHA256=hashlib.sha256(args.metadata.read_bytes()).hexdigest(),
        shaderSHA256AtEvaluation=hashlib.sha256(shader).hexdigest(),assetSHA256=asset_hash,
        assumptions="Orthographic air-camera rays, metre-to-mm conversion, +Z eye axis, exact analytic corneal spheres truncated to the modelled caps, independently bracketed mean iris surface. No measured subject optics, GPU render or third-party implementation is used.",
        externalComparison="Fedtke, Manns and Ho, Optics Express (2010), DOI 10.1364/OE.18.022364. Off-axis shifts depend on the optical geometry.",
        results=results,glbMeasurements=actual,
        comparisonWithRetiredAdditiveMorphAndApproximateEuler=gaze_alignment(optical))
    report["checks"]=dict(noIrisVerticesPenetrateCornea=all(v["irisVerticesInsideCornealLayer"]==0 for v in actual.values()),
        globeMeshMatchesDeclaredSpheres=all(v["corneaVertexMaxDistanceToOneOfTwoDeclaredSpheresMm"]<.001 for v in actual.values()),
        revisedMarchBracketsLowProfileAcrossTestedAngles=all(x["raysReachingRequestedIris"]>0 and
            x["revised64DepthStrideBrackets"]==x["raysReachingRequestedIris"] for x in results["conservativeLowHeightRayChecks"].values()),
        snellAndReverseWithinTolerance=all(value<1e-10 for key,value in
            results["snellAndReverseChecks"].items() if key!="rays"))
    args.out.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(json.dumps({name:results[name] for name in ("axisDeflectionDegrees","paraxialMagnification","paraxialEntrancePupilDepthFromFrontApexMm","minimumBackToBaseIrisClearanceMm","frontalPupilDiameterAcrossControls")} ,indent=2))
    print("30 degree",oblique["30"],"geometry",report["glbMeasurements"])
    if not all(report["checks"].values()):
        raise SystemExit("A geometry or ray-tracing check failed. See the generated report.")


if __name__=="__main__":
    main()
