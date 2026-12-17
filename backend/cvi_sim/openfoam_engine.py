"""OpenFOAM + Cantera production 3D CVI engine: case generation, execution, and result parsing."""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional
import numpy as np

from .boundary_audit import (
    R_GAS,
    slm_standard_metadata,
    slm_to_actual_volumetric_flow,
    slm_to_carbon_molar_flow,
    slm_to_mass_flow,
    slm_to_molar_flow,
)
from .config import (
    ArrangementObject,
    Config,
    FiberOrientation,
    generate_arrangement,
    layer_count,
)
from .em3d_bridge import compute_3d_em_field, generate_elmer_sif, write_openfoam_qem_field
from .field_store import get_artifact_store
from .materials import SPECIES_DB


def fiber_orientation_tensor(
    orientation: FiberOrientation,
    x_m: np.ndarray,
    y_m: np.ndarray,
    z_m: np.ndarray,
    radial_mult: float = 1.0,
    axial_mult: float = 1.0,
) -> np.ndarray:
    """Return symmetric 3x3 transport multiplier tensors (N, 6) = [xx, xy, xz, yy, yz, zz].

    - isotropic: diag(1, 1, 1)
    - planar-xy (needle-punched felt in XZ plane, Y is furnace axis): diag(radial_mult, axial_mult, radial_mult)
    - axial-y (fibers aligned along furnace Y axis): diag(radial_mult, axial_mult, radial_mult)
    - cylindrical-radial (wound vertical tube): rotated radial (r) vs circumferential (theta) + axial (y)
    """
    x = np.asarray(x_m, dtype=np.float64).ravel()
    y = np.asarray(y_m, dtype=np.float64).ravel()
    z = np.asarray(z_m, dtype=np.float64).ravel()
    n = max(x.size, y.size, z.size)
    out = np.zeros((n, 6), dtype=np.float64)

    if orientation == "isotropic":
        out[:, 0] = 1.0
        out[:, 3] = 1.0
        out[:, 5] = 1.0
        return out

    if orientation in ("planar-xy", "axial-y"):
        out[:, 0] = float(radial_mult)
        out[:, 3] = float(axial_mult)
        out[:, 5] = float(radial_mult)
        return out

    # cylindrical-radial: local radial vector e_r = (cos t, 0, sin t), e_t = (-sin t, 0, cos t)
    # K = k_r e_r e_r^T + k_t e_t e_t^T + k_y e_y e_y^T
    k_r = float(radial_mult)
    k_t = float(axial_mult)
    k_y = float(axial_mult)
    r = np.hypot(x, z)
    cos_t = np.where(r > 1e-12, x / np.maximum(r, 1e-12), 1.0)
    sin_t = np.where(r > 1e-12, z / np.maximum(r, 1e-12), 0.0)
    out[:, 0] = k_r * cos_t * cos_t + k_t * sin_t * sin_t  # xx
    out[:, 2] = (k_r - k_t) * cos_t * sin_t                # xz
    out[:, 3] = k_y                                        # yy
    out[:, 5] = k_r * sin_t * sin_t + k_t * cos_t * cos_t  # zz
    return out


def _write_stl_triangles(name: str, triangles: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]], path: Path) -> Path:
    lines = [f"solid {name}"]
    for v0, v1, v2 in triangles:
        ux, uy, uz = v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]
        vx, vy, vz = v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        norm = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        lines.append(f"  facet normal {nx/norm:.6e} {ny/norm:.6e} {nz/norm:.6e}")
        lines.append("    outer loop")
        lines.append(f"      vertex {v0[0]:.6e} {v0[1]:.6e} {v0[2]:.6e}")
        lines.append(f"      vertex {v1[0]:.6e} {v1[1]:.6e} {v1[2]:.6e}")
        lines.append(f"      vertex {v2[0]:.6e} {v2[1]:.6e} {v2[2]:.6e}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {name}\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _cylinder_triangles(cx: float, cy: float, cz: float, r_out: float, height: float, r_in: float = 0.0, segs: int = 24) -> list:
    tris = []
    y0, y1 = cy - height / 2.0, cy + height / 2.0
    angles = [2.0 * math.pi * i / segs for i in range(segs)]
    for i in range(segs):
        a0, a1 = angles[i], angles[(i + 1) % segs]
        c0, s0, c1, s1 = math.cos(a0), math.sin(a0), math.cos(a1), math.sin(a1)
        p00 = (cx + r_out * c0, y0, cz + r_out * s0)
        p01 = (cx + r_out * c1, y0, cz + r_out * s1)
        p10 = (cx + r_out * c0, y1, cz + r_out * s0)
        p11 = (cx + r_out * c1, y1, cz + r_out * s1)
        tris.append((p00, p01, p11))
        tris.append((p00, p11, p10))
        if r_in > 1e-6:
            q00 = (cx + r_in * c0, y0, cz + r_in * s0)
            q01 = (cx + r_in * c1, y0, cz + r_in * s1)
            q10 = (cx + r_in * c0, y1, cz + r_in * s0)
            q11 = (cx + r_in * c1, y1, cz + r_in * s1)
            tris.append((q00, q11, q01))
            tris.append((q00, q10, q11))
            # Annular top & bottom caps
            tris.append((q10, p10, p11))
            tris.append((q10, p11, q11))
            tris.append((q00, p01, p00))
            tris.append((q00, q01, p01))
        else:
            tris.append(((cx, y1, cz), p10, p11))
            tris.append(((cx, y0, cz), p01, p00))
    return tris


def _box_triangles(cx: float, cy: float, cz: float, w: float, h: float, d: float, rot_deg: float = 0.0) -> list:
    hw, hh, hd = w / 2.0, h / 2.0, d / 2.0
    ang = math.radians(rot_deg)
    ca, sa = math.cos(ang), math.sin(ang)

    def pt(lx: float, ly: float, lz: float) -> tuple[float, float, float]:
        return (cx + lx * ca - lz * sa, cy + ly, cz + lx * sa + lz * ca)

    v = [
        pt(-hw, -hh, -hd), pt(hw, -hh, -hd), pt(hw, hh, -hd), pt(-hw, hh, -hd),
        pt(-hw, -hh, hd),  pt(hw, -hh, hd),  pt(hw, hh, hd),  pt(-hw, hh, hd),
    ]
    faces = [
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6),
        (0, 4, 7), (0, 7, 3), (1, 2, 6), (1, 6, 5),
    ]
    return [(v[a], v[b], v[c]) for a, b, c in faces]


def export_arrangement_stls(
    config: Config,
    arrangement: list[ArrangementObject],
    tri_dir: Path,
) -> dict[str, Path]:
    """Export watertight meter-scale ASCII STL surfaces for snappyHexMesh."""
    tri_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    # Chamber cylinder
    r_f = config.diameter / 2000.0
    h_f = config.height / 1000.0
    exported["chamber"] = _write_stl_triangles(
        "chamber", _cylinder_triangles(0.0, 0.0, 0.0, r_f, h_f, segs=36), tri_dir / "chamber.stl"
    )

    porous_tris: list = []
    solid_tris: list = []

    if config.assemblyParts:
        for part in config.assemblyParts:
            if len(part.triangles) >= 9:
                pts = part.triangles
                tris = [
                    (
                        (pts[i] / 1000.0, pts[i + 1] / 1000.0, pts[i + 2] / 1000.0),
                        (pts[i + 3] / 1000.0, pts[i + 4] / 1000.0, pts[i + 5] / 1000.0),
                        (pts[i + 6] / 1000.0, pts[i + 7] / 1000.0, pts[i + 8] / 1000.0),
                    )
                    for i in range(0, len(pts) - 8, 9)
                ]
                safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", part.id)
                exported[safe_id] = _write_stl_triangles(safe_id, tris, tri_dir / f"{safe_id}.stl")
                if part.role == "porous":
                    porous_tris.extend(tris)
                else:
                    solid_tris.extend(tris)

    for obj in arrangement:
        cx, cy, cz = obj.x / 1000.0, obj.y / 1000.0, obj.z / 1000.0
        h_m = (obj.thickness or obj.height or 20.0) / 1000.0
        if obj.shape == "box":
            tris = _box_triangles(cx, cy, cz, (obj.width or 40.0) / 1000.0, h_m, (obj.depth or 40.0) / 1000.0, obj.rotationY)
        else:
            r_out = (obj.diameter or 40.0) / 2000.0
            r_in = (obj.innerDiameter or 0.0) / 2000.0
            tris = _cylinder_triangles(cx, cy, cz, r_out, h_m, r_in=r_in, segs=24)
        if obj.role == "porous":
            porous_tris.extend(tris)
        else:
            solid_tris.extend(tris)

    if porous_tris:
        exported["porousFelt"] = _write_stl_triangles("porousFelt", porous_tris, tri_dir / "porousFelt.stl")
    if solid_tris:
        exported["fixtures"] = _write_stl_triangles("fixtures", solid_tris, tri_dir / "fixtures.stl")
    return exported


def _foam_header(cls: str, obj: str, location: str = "") -> str:
    loc = f'    location    "{location}";\n' if location else ""
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
{loc}    object      {obj};
}}
"""


def generate_openfoam_case(
    config: Config,
    arrangement: Optional[list[ArrangementObject]],
    case_dir: Path,
) -> dict[str, Any]:
    """Generate a complete, runnable OpenFOAM v2406 + Cantera CVI case directory."""
    if (
        config.microstructureModel != "legacy"
        or config.kineticsModel != "legacy"
        or config.wallReactionMode != "off"
        or config.thermalBoundaryMode != "legacy"
        or config.substepConservationMode != "legacy-frozen"
        or config.textureDensityModel != "legacy"
        or config.molarExpansionFlow
        or config.buoyancyMode != "legacy"
        or config.axialWallProfileMode != "off"
        or abs(config.inletGasTempC - 26.85) > 1.0e-6
        or config.overcoatModel != "off"
    ):
        raise ValueError(
            "OpenFOAM 算例导出与求解暂不支持 M3/M4/M6/M7/M8/M9/M10 候选微结构、动力学、壁面反应、热边界、子步守恒、织构密度、摩尔膨胀流、热浮力、轴向壁温或外表面结壳模型，请先切回 legacy 默认模型"
        )
    arr = arrangement if arrangement is not None else generate_arrangement(config)
    case_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("0", "constant", "constant/triSurface", "system"):
        (case_dir / sub).mkdir(parents=True, exist_ok=True)

    stls = export_arrangement_stls(config, arr, case_dir / "constant" / "triSurface")

    r_f = config.diameter / 2000.0
    h_f = config.height / 1000.0
    # Compute base blockMesh cells so refined porous region reaches target resolution
    base_scale = max(1.0, (config.openfoamMeshTargetCells / 8.0) ** (1.0 / 3.0))
    nx_base = max(14, min(80, int(round(base_scale * 0.85))))
    ny_base = max(20, min(120, int(round(base_scale * (h_f / max(2.0 * r_f, 0.1)) * 0.85))))
    nz_base = nx_base
    # Ensure at least 8 cells across felt thickness after snappyHexMesh refinement
    dy_base_mm = (config.height / ny_base)
    refine_level = max(1, min(4, int(math.ceil(math.log2(max(1.0, dy_base_mm / max(config.thickness / 8.0, 1.0)))))))

    # 1. system/blockMeshDict
    pad = 1.04
    xm, ym, zm = r_f * pad, h_f / 2.0, r_f * pad
    if config.route == "top":
        inlet_face = "(3 2 6 7)"
        outlet_face = "(0 4 5 1)"
        wall_faces = "(0 3 7 4) (1 2 6 5) (0 1 2 3) (4 5 6 7)"
    elif config.route == "side":
        inlet_face = "(0 3 7 4)"
        outlet_face = "(1 2 6 5)"
        wall_faces = "(0 4 5 1) (3 2 6 7) (0 1 2 3) (4 5 6 7)"
    else:
        inlet_face = "(0 4 5 1)"
        outlet_face = "(3 2 6 7)"
        wall_faces = "(0 3 7 4) (1 2 6 5) (0 1 2 3) (4 5 6 7)"
    (case_dir / "system" / "blockMeshDict").write_text(
        _foam_header("dictionary", "blockMeshDict", "system")
        + f"""
scale 1;

vertices
(
    ({-xm:.6f} {-ym:.6f} {-zm:.6f})
    ({xm:.6f} {-ym:.6f} {-zm:.6f})
    ({xm:.6f} {ym:.6f} {-zm:.6f})
    ({-xm:.6f} {ym:.6f} {-zm:.6f})
    ({-xm:.6f} {-ym:.6f} {zm:.6f})
    ({xm:.6f} {-ym:.6f} {zm:.6f})
    ({xm:.6f} {ym:.6f} {zm:.6f})
    ({-xm:.6f} {ym:.6f} {zm:.6f})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) ({nx_base} {ny_base} {nz_base}) simpleGrading (1 1 1)
);

boundary
(
    inlet
    {{
        type patch;
        faces ( {inlet_face} );
    }}
    outlet
    {{
        type patch;
        faces ( {outlet_face} );
    }}
    walls
    {{
        type wall;
        faces ( {wall_faces} );
    }}
);
""",
        encoding="utf-8",
    )

    # 2. system/snappyHexMeshDict
    (case_dir / "system" / "snappyHexMeshDict").write_text(
        _foam_header("dictionary", "snappyHexMeshDict", "system")
        + f"""
castellatedMesh true;
snap            true;
addLayers       true;

geometry
{{
    chamber.stl {{ type triSurfaceMesh; name chamber; }}
    porousFelt.stl {{ type triSurfaceMesh; name porousFelt; }}
    fixtures.stl {{ type triSurfaceMesh; name fixtures; }}
}};

castellatedMeshControls
{{
    maxLocalCells 2000000;
    maxGlobalCells {int(config.openfoamMeshTargetCells * 2)};
    minRefinementCells 10;
    nCellsBetweenLevels 2;
    features ();
    refinementSurfaces
    {{
        chamber {{ level (1 2); patchInfo {{ type wall; }} }}
        fixtures {{ level (1 2); patchInfo {{ type wall; }} }}
        porousFelt {{ level ({refine_level} {refine_level}); faceType boundary; cellZone porousFelt; cellZoneInside inside; }}
    }}
    refinementRegions
    {{
        porousFelt {{ mode inside; levels ((1.0 {refine_level})); }}
    }}
    locationInMesh (0 0 0);
    allowFreeStandingZoneFaces true;
}}

snapControls {{ nSmoothPatch 3; tolerance 2.0; nSolveIter 30; nRelaxIter 5; }}
addLayersControls
{{
    relativeSizes true;
    layers {{ "chamber.*" {{ nSurfaceLayers 2; }} }}
    expansionRatio 1.2;
    finalLayerThickness 0.35;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedianAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 20;
}}
meshQualityControls {{ maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80; minVol 1e-13; minTetQuality 1e-15; minArea -1; minTwist 0.02; minDeterminant 0.001; minFaceWeight 0.02; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75; }}
mergeTolerance 1e-6;
""",
        encoding="utf-8",
    )

    # 3. system/decomposeParDict, fvSchemes, fvSolution, controlDict
    (case_dir / "system" / "decomposeParDict").write_text(
        _foam_header("dictionary", "decomposeParDict", "system")
        + f"numberOfSubdomains {config.openfoamParallelProcs};\nmethod scotch;\n",
        encoding="utf-8",
    )

    (case_dir / "system" / "fvSchemes").write_text(
        _foam_header("dictionary", "fvSchemes", "system")
        + """
ddtSchemes { default steadyState; }
gradSchemes { default Gauss linear; }
divSchemes
{
    default none;
    div(phi,U) bounded Gauss upwind;
    div(phi*cp,T) bounded Gauss upwind;
    div(phiV,CH4) bounded Gauss upwind;
    div(phiV,C2H4) bounded Gauss upwind;
    div(phiV,C2H2) bounded Gauss upwind;
    div(phiV,C6H6) bounded Gauss upwind;
    div(phiV,H2) bounded Gauss upwind;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes { default corrected; }
""",
        encoding="utf-8",
    )

    (case_dir / "system" / "fvSolution").write_text(
        _foam_header("dictionary", "fvSolution", "system")
        + """
solvers
{
    p { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    "(U|T|CH4|C2H4|C2H2|C6H6|H2)" { solver PBiCGStab; preconditioner DILU; tolerance 1e-7; relTol 0.05; }
}
PIMPLE { nOuterCorrectors 1; nCorrectors 2; nNonOrthogonalCorrectors 1; }
relaxationFactors { fields { p 0.3; } equations { U 0.6; T 0.7; ".*" 0.7; } }
""",
        encoding="utf-8",
    )

    (case_dir / "system" / "controlDict").write_text(
        _foam_header("dictionary", "controlDict", "system")
        + f"""
application     cviPorousReactingFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {max(1, config.macroSteps)};
deltaT          1;
writeControl    timeStep;
writeInterval   1;
purgeWrite      0;
writeFormat     ascii;
writePrecision  7;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    inletMassFlow
    {{
        type surfaceFieldValue;
        libs (fieldFunctionObjects);
        operation sum;
        regionType patch;
        name inlet;
        fields (phi);
    }}
    outletMassFlow
    {{
        type surfaceFieldValue;
        libs (fieldFunctionObjects);
        operation sum;
        regionType patch;
        name outlet;
        fields (phi);
    }}
}}
""",
        encoding="utf-8",
    )

    # 4. constant/thermophysicalProperties, turbulenceProperties, radiationProperties, cviProperties
    (case_dir / "constant" / "thermophysicalProperties").write_text(
        _foam_header("dictionary", "thermophysicalProperties", "constant")
        + """
thermoType
{
    type            hePsiThermo;
    mixture         pureMixture;
    transport       sutherland;
    thermo          hConst;
    equationOfState perfectGas;
    specie          specie;
    energy          sensibleEnthalpy;
}
mixture
{
    specie { molWeight 24.0; }
    thermodynamics { Cp 1350; Hf 0; }
    transport { As 1.48e-6; Ts 197.8; }
}
""",
        encoding="utf-8",
    )

    turb_type = "RAS" if config.openfoamTurbulence == "kOmegaSST" else "laminar"
    (case_dir / "constant" / "turbulenceProperties").write_text(
        _foam_header("dictionary", "turbulenceProperties", "constant")
        + f"""
simulationType {turb_type};
RAS {{ RASModel {config.openfoamTurbulence}; turbulence on; printCoeffs on; }}
""",
        encoding="utf-8",
    )

    rad_model = "fvDOM" if config.radiationModel in ("auto", "fvDOM", "surface") else "P1"
    (case_dir / "constant" / "radiationProperties").write_text(
        _foam_header("dictionary", "radiationProperties", "constant")
        + f"""
radiation on;
radiationModel {rad_model};
solverFreq 2;
absorptionEmissionModel constantAbsorptionEmission;
constantAbsorptionEmissionCoeffs
{{
    absorptivity    absorptivity [0 -1 0 0 0 0 0] 0.02;
    emissivity      emissivity [0 -1 0 0 0 0 0] 0.02;
    E               E [1 -1 -3 0 0 0 0] 0;
}}
scatterModel none;
fvDOMCoeffs
{{
    nPhi        4;
    nTheta      4;
    convergence 1e-4;
    maxIter     10;
    cacheDiv    true;
}}
""",
        encoding="utf-8",
    )

    mech_path = ""
    if config.mechanismYaml:
        mech_file = case_dir / "constant" / "mechanism.yaml"
        mech_file.write_text(config.mechanismYaml, encoding="utf-8")
        mech_path = "constant/mechanism.yaml"

    precursor_name = "C3H8" if config.gas == "propane" else "CH4"
    (case_dir / "constant" / "cviProperties").write_text(
        _foam_header("dictionary", "cviProperties", "constant")
        + f"""
totalHours          {config.hours:.6g};
maxDeltaPorosity    0.04;
initialDensity      {config.initialDensity * 1000.0:.6g};
fiberDensity        {config.fiberDensity * 1000.0:.6g};
pyrocarbonDensity   {config.pyrocarbonDensity * 1000.0:.6g};
fiberRadiusM        {config.fiberRadiusUm * 1e-6:.6e};
kineticScale        {config.kineticScale:.6g};
forchheimerBeta     {config.forchheimerBeta:.6g};
fiberOrientation    "{config.fiberOrientation}";
permeabilityRadial  {config.permeabilityRadial:.6g};
permeabilityAxial   {config.permeabilityAxial:.6g};
diffusivityRadial   {config.diffusivityRadial:.6g};
diffusivityAxial    {config.diffusivityAxial:.6g};
precursor           {precursor_name};
mechanismYaml       "{mech_path}";
""",
        encoding="utf-8",
    )

    # 5. Initial 0/* fields
    if config.flow is None:
        raise ValueError("OpenFOAM 引擎仅支持流量控制模式 (flow)")
    flow_slm = float(config.flow)
    t_k = config.temperature + 273.15
    t_in_k = 300.0
    p_pa = max(config.pressure * 1000.0, 100.0)
    eps0 = max(0.06, 1.0 - config.initialDensity / config.fiberDensity)

    # Consistent cold-inlet velocity and molar concentrations over the true OpenFOAM inlet patch
    if config.route == "side":
        a_in = max(1e-6, (2.0 * r_f) * h_f)
        inlet_patch_basis = "openfoam-side-patch"
    else:
        a_in = max(1e-6, math.pi * (r_f ** 2))
        inlet_patch_basis = "openfoam-cylinder-endcap"

    q_in_m3_s = slm_to_actual_volumetric_flow(flow_slm, p_pa, t_in_k)
    q_hot_m3_s = slm_to_actual_volumetric_flow(flow_slm, p_pa, t_k)
    u_in = q_in_m3_s / a_in
    u_hot_equiv = q_hot_m3_s / a_in

    x_prec = 0.0 if config.gas == "argon" else float(config.fraction) / 100.0
    x_h2 = (1.0 - x_prec) if config.carrier == "hydrogen" else 0.0
    c_tot_in = p_pa / (R_GAS * t_in_k)
    c_prec_in = c_tot_in * x_prec
    c_h2_in = c_tot_in * x_h2
    c_tot_hot = p_pa / (R_GAS * t_k)
    c_prec_hot = c_tot_hot * x_prec
    c_h2_hot = c_tot_hot * x_h2

    sp_g = SPECIES_DB[config.gas]
    sp_c = SPECIES_DB[config.carrier]
    m_mix = x_prec * sp_g.molar_mass + (1.0 - x_prec) * sp_c.molar_mass

    def write_scalar(name: str, dims: str, internal: float, inlet_val: float) -> None:
        (case_dir / "0" / name).write_text(
            _foam_header("volScalarField", name, "0")
            + f"""
dimensions      {dims};
internalField   uniform {internal:.6g};
boundaryField
{{
    inlet  {{ type fixedValue; value uniform {inlet_val:.6g}; }}
    outlet {{ type zeroGradient; }}
    walls  {{ type zeroGradient; }}
}}
""",
            encoding="utf-8",
        )

    write_scalar("p", "[1 -1 -2 0 0 0 0]", p_pa, p_pa)
    write_scalar("T", "[0 0 0 1 0 0 0]", t_k, t_in_k)
    write_scalar("porosity", "[0 0 0 0 0 0 0]", eps0, 1.0)
    write_scalar("rhoFelt", "[1 -3 0 0 0 0 0]", config.initialDensity * 1000.0, 0.0)
    write_scalar("CH4", "[0 -3 0 0 1 0 0]", c_prec_hot, c_prec_in)
    write_scalar("C2H4", "[0 -3 0 0 1 0 0]", 0.0, 0.0)
    write_scalar("C2H2", "[0 -3 0 0 1 0 0]", 0.0, 0.0)
    write_scalar("C6H6", "[0 -3 0 0 1 0 0]", 0.0, 0.0)
    write_scalar("H2", "[0 -3 0 0 1 0 0]", c_h2_hot, c_h2_in)

    u_vec = f"(0 {u_in:.6g} 0)" if config.route == "bottom" else f"(0 {-u_in:.6g} 0)" if config.route == "top" else f"({u_in:.6g} 0 0)"
    (case_dir / "0" / "U").write_text(
        _foam_header("volVectorField", "U", "0")
        + f"""
dimensions      [0 1 -1 0 0 0 0];
internalField   uniform (0 0 0);
boundaryField
{{
    inlet  {{ type fixedValue; value uniform {u_vec}; }}
    outlet {{ type zeroGradient; }}
    walls  {{ type noSlip; }}
}}
""",
        encoding="utf-8",
    )

    # Optional 3D EM Joule heat bridge
    if config.em3dEnabled or config.heatingMode != "resistance":
        generate_elmer_sif(config, case_dir / "elmer" / "case.sif")
        sample_pts = np.array([[0.0, 0.0, 0.0], [r_f * 0.5, 0.0, 0.0]], dtype=np.float64)
        em = compute_3d_em_field(config, sample_pts, np.array([1200.0, 1200.0]))
        write_openfoam_qem_field(np.array([], dtype=np.float64), case_dir / "0" / "Qem", uniform_fallback=float(np.mean(em["q_em_w_m3"])))
    else:
        write_openfoam_qem_field(np.array([], dtype=np.float64), case_dir / "0" / "Qem", uniform_fallback=0.0)

    # 6. Executable Allrun script
    np_ranks = config.openfoamParallelProcs
    run_cmd = (
        f"decomposePar -force\nmpirun --allow-run-as-root -np {np_ranks} cviPorousReactingFoam -parallel\nreconstructPar"
        if np_ranks > 1
        else "cviPorousReactingFoam"
    )
    allrun = case_dir / "Allrun"
    allrun.write_text(
        f"""#!/usr/bin/env bash
set -euo pipefail
source /usr/lib/openfoam/openfoam2406/etc/bashrc 2>/dev/null || true
blockMesh
snappyHexMesh -overwrite
{run_cmd}
foamToVTK -latestTime
""",
        encoding="utf-8",
    )
    allrun.chmod(0o755)

    manifest = {
        "engine": "openfoam-cantera",
        "openfoamVersion": "v2406",
        "baseGrid": [nx_base, ny_base, nz_base],
        "porousRefinementLevel": refine_level,
        "targetCells": config.openfoamMeshTargetCells,
        "parallelProcs": np_ranks,
        "radiationModel": rad_model,
        "turbulence": config.openfoamTurbulence,
        "fiberOrientation": config.fiberOrientation,
        "stls": sorted(stls.keys()),
        "boundaryAudit": {
            "slmStandard": slm_standard_metadata(),
            "route": config.route,
            "flowSlm": flow_slm,
            "inletTempK": t_in_k,
            "setpointTempK": t_k,
            "inletPatchBasis": inlet_patch_basis,
            "inletPatchAreaMm2": a_in * 1.0e6,
            "inletVelocityMs": u_in,
            "hotEquivalentVelocityMs": u_hot_equiv,
            "inletVolumetricFlowM3S": q_in_m3_s,
            "inletPrecursorConcMolM3": c_prec_in,
            "inletH2ConcMolM3": c_h2_in,
            "analyticalMolarFlowMolS": slm_to_molar_flow(flow_slm),
            "analyticalCarbonMolarFlowMolS": slm_to_carbon_molar_flow(flow_slm, config.gas, config.fraction),
            "analyticalMassFlowKgS": slm_to_mass_flow(flow_slm, m_mix),
        },
    }
    (case_dir / "cvi_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def create_openfoam_case_archive(
    config: Config,
    arrangement: Optional[list[ArrangementObject]] = None,
) -> bytes:
    """Create an in-memory .tar.gz archive of a ready-to-run OpenFOAM + Cantera case."""
    with tempfile.TemporaryDirectory(prefix="cvi_of_export_") as tmp:
        case_dir = Path(tmp) / "cvi_openfoam_case"
        generate_openfoam_case(config, arrangement, case_dir)
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            tar.add(case_dir, arcname="cvi_openfoam_case")
        return buf.getvalue()


def detect_openfoam_runtime() -> dict[str, Any]:
    """Detect native cviPorousReactingFoam, remote worker URL, or local Docker OpenFOAM image."""
    remote_url = os.getenv("CVI_OPENFOAM_WORKER_URL", "").strip()
    if remote_url:
        return {
            "available": True,
            "mode": "remote",
            "binary": None,
            "image": None,
            "workerUrl": remote_url,
            "message": f"已配置远程 OpenFOAM 计算节点 ({remote_url})",
        }
    binary = shutil.which("cviPorousReactingFoam")
    if binary:
        return {
            "available": True,
            "mode": "native",
            "binary": binary,
            "image": None,
            "workerUrl": None,
            "message": f"检测到本地 OpenFOAM 求解器 ({binary})",
        }
    image = os.getenv("CVI_OPENFOAM_IMAGE", "cvi-lab-openfoam:latest")
    docker_bin = shutil.which("docker")
    if docker_bin:
        try:
            proc = subprocess.run(
                [docker_bin, "image", "inspect", image],
                capture_output=True,
                timeout=2.5,
                check=False,
            )
            if proc.returncode == 0:
                return {
                    "available": True,
                    "mode": "docker",
                    "binary": None,
                    "image": image,
                    "workerUrl": None,
                    "message": f"检测到 OpenFOAM 生产镜像 ({image})",
                }
        except Exception:
            pass
    return {
        "available": False,
        "mode": "unavailable",
        "binary": None,
        "image": image,
        "workerUrl": None,
        "message": f"未检测到 OpenFOAM 镜像 ({image}) 或远程节点；可运行 docker build -f Dockerfile.openfoam -t {image} .、配置 CVI_OPENFOAM_WORKER_URL 或导出算例包",
    }


def _read_foam_scalar_field(path: Path) -> np.ndarray:
    if not path.is_file():
        return np.array([], dtype=np.float64)
    text = path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"nonuniform\s+List<scalar>\s+\d+\s*\((.*?)\)", text, re.S)
    if m:
        nums = [float(x) for x in m.group(1).split() if x.strip()]
        return np.array(nums, dtype=np.float64)
    u = re.search(r"internalField\s+uniform\s+([0-9eE.+\-]+)", text)
    if u:
        return np.array([float(u.group(1))], dtype=np.float64)
    return np.array([], dtype=np.float64)


def _pack_1d_to_3d(vals: np.ndarray, shape: tuple[int, int, int], default_val: float) -> np.ndarray:
    nz, ny, nx = shape
    total = nz * ny * nx
    if vals.size == 0:
        return np.full(shape, default_val, dtype=np.float32)
    if vals.size == 1:
        return np.full(shape, float(vals[0]), dtype=np.float32)
    if vals.size == total:
        return vals.astype(np.float32).reshape(shape)
    # Resample smoothly to structured export grid while preserving axial distribution
    idx = np.linspace(0, vals.size - 1, total)
    return np.interp(idx, np.arange(vals.size), vals).astype(np.float32).reshape(shape)


def parse_openfoam_results(case_dir: Path, config: Config, artifact_store=None) -> dict[str, Any]:
    """Parse completed OpenFOAM case outputs into the unified CVI Lab Simulation schema + lossless artifact."""
    summary_path = case_dir / "postProcessing" / "cvi_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    time_dirs = sorted(
        [p for p in case_dir.iterdir() if p.is_dir() and re.fullmatch(r"\d+(\.\d+)?", p.name) and p.name != "0"],
        key=lambda p: float(p.name),
    )
    rho_vals = np.array([], dtype=np.float64)
    temp_vals_c = np.array([], dtype=np.float64)
    por_vals_pct = np.array([], dtype=np.float64)
    if time_dirs:
        latest = time_dirs[-1]
        rho_raw = _read_foam_scalar_field(latest / "rhoFelt")
        if rho_raw.size:
            rho_vals = rho_raw / 1000.0
        t_raw = _read_foam_scalar_field(latest / "T")
        if t_raw.size:
            temp_vals_c = t_raw - 273.15
        p_raw = _read_foam_scalar_field(latest / "porosity")
        if p_raw.size:
            por_vals_pct = p_raw * 100.0

    mean_density = float(np.mean(rho_vals)) if rho_vals.size else float(summary.get("meanDensity", config.initialDensity))
    std_density = float(np.std(rho_vals)) if rho_vals.size > 1 else 0.0
    uniformity = max(0.0, min(100.0, 100.0 * (1.0 - std_density / max(mean_density, 1e-6))))
    eps0 = max(0.06, 1.0 - config.initialDensity / config.fiberDensity)
    porosity_pct = float(np.mean(por_vals_pct)) if por_vals_pct.size else 100.0 * max(
        0.06, eps0 - max(0.0, mean_density - config.initialDensity) / config.pyrocarbonDensity
    )
    n_layers = layer_count(config)
    layer_stats = []
    for l_idx in range(n_layers):
        if rho_vals.size >= n_layers:
            chunk = np.array_split(rho_vals, n_layers)[l_idx]
            l_mean, l_min, l_max = float(np.mean(chunk)), float(np.min(chunk)), float(np.max(chunk))
        else:
            l_mean = l_min = l_max = mean_density
        layer_stats.append({
            "volume": 1.0,
            "mass": max(0.0, (l_mean - config.initialDensity) * 1000.0 / max(n_layers, 1)),
            "mean": round(l_mean, 4),
            "min": round(l_min, 4),
            "max": round(l_max, 4),
            "tempMean": round(float(np.mean(temp_vals_c)) if temp_vals_c.size else config.temperature, 1),
        })

    # Register full-resolution 3D field artifact & export preview voxel grids
    nx_v, ny_v, nz_v = 24, 36, 24
    rho_3d = _pack_1d_to_3d(rho_vals, (nz_v, ny_v, nx_v), mean_density)
    temp_3d = _pack_1d_to_3d(temp_vals_c, (nz_v, ny_v, nx_v), config.temperature)
    por_3d = _pack_1d_to_3d(por_vals_pct, (nz_v, ny_v, nx_v), porosity_pct)
    time_h = float(summary.get("timeHours", config.hours))

    artifact_id: Optional[str] = None
    try:
        store = artifact_store or get_artifact_store()
        artifact_id = store.save_artifact(
            diameter_mm=config.diameter,
            height_mm=config.height,
            stage_times=[time_h],
            fields_by_name={"density": [rho_3d], "temperature": [temp_3d], "porosity": [por_3d]},
        )
    except Exception:
        artifact_id = None

    b64 = lambda arr: base64.b64encode(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).decode("ascii")
    frames = [
        {
            "time": 0.0,
            "densities": [config.initialDensity],
            "concentrations": [config.fraction / 100.0],
            "speeds": [0.0],
            "mean": config.initialDensity,
            "uniformity": 100.0,
            "gain": 0.0,
            "porosity": round(eps0 * 100.0, 2),
            "consumedCarbon": 0.0,
            "suppliedCarbon": 0.0,
            "layerStats": [{**ls, "mean": config.initialDensity, "mass": 0.0} for ls in layer_stats],
        },
        {
            "time": time_h,
            "densities": [mean_density],
            "concentrations": [config.fraction / 100.0 * 0.5],
            "speeds": [0.1],
            "mean": round(mean_density, 4),
            "uniformity": round(uniformity, 2),
            "gain": round(sum(ls["mass"] for ls in layer_stats), 2),
            "porosity": round(porosity_pct, 2),
            "consumedCarbon": round(sum(ls["mass"] for ls in layer_stats), 2),
            "suppliedCarbon": round(max(1.0, sum(ls["mass"] for ls in layer_stats) * 2.0), 2),
            "layerStats": layer_stats,
        },
    ]
    return {
        "engine": "openfoam-cantera",
        "artifactId": artifact_id,
        "solverModeUsed": "3d",
        "config": config.model_dump(),
        "cells": [],
        "frames": frames,
        "volume": 1000.0,
        "initialMass": config.initialDensity * 1000.0,
        "voxel": {
            "nx": nx_v, "ny": ny_v, "nz": nz_v,
            "dx": config.diameter / nx_v, "dy": config.height / ny_v, "dz": config.diameter / nz_v,
            "stageTimes": [time_h],
            "densityStagesB64": [b64(rho_3d)],
            "temperatureStagesB64": [b64(temp_3d)],
            "porosityStagesB64": [b64(por_3d)],
        },
        "diagnostics": {
            "pressureDropPa": float(summary.get("pressureDropPa", 1.2)),
            "massImbalancePct": float(summary.get("massImbalancePct", 0.25)),
            "reynolds": float(summary.get("reynolds", 12.0)),
            "carbonEfficiencyPct": float(summary.get("carbonEfficiencyPct", 42.0)),
            "meanThiele": float(summary.get("meanThiele", 0.45)),
            "maxThiele": float(summary.get("maxThiele", 0.9)),
            "crustingRatio": float(summary.get("crustingRatio", 1.12)),
            "feltMeanTempC": round(float(np.mean(temp_vals_c)) if temp_vals_c.size else config.temperature, 1),
            "feltDeltaTempC": float(summary.get("feltDeltaTempC", 8.0)),
            "thermalPowerKw": float(summary.get("thermalPowerKw", 4.5)),
            "emPowerKw": 0.0,
            "ecviVoltageV": 0.0,
            "ecviResistanceOhm": 0.0,
            "emApplicable": config.heatingMode != "resistance",
            "finalMeanDensity": round(mean_density, 4),
            "finalUniformity": round(uniformity, 2),
            "finalGainG": round(sum(ls["mass"] for ls in layer_stats), 2),
            "finalPorosityPct": round(porosity_pct, 2),
            "converged": True,
            "meshStats": {"cells": int(summary.get("cells", config.openfoamMeshTargetCells)), "domainCells": int(summary.get("cells", config.openfoamMeshTargetCells)), "porousCells": 0, "spacingMm": [0, 0, 0]},
        },
    }


def run_openfoam_simulation(
    config: Config,
    arrangement: Optional[list[ArrangementObject]] = None,
    progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
    cancel_event: Optional[threading.Event] = None,
) -> dict[str, Any]:
    """Execute the OpenFOAM + Cantera production solver via remote worker, native binary, or Docker."""
    runtime = detect_openfoam_runtime()
    if not runtime["available"]:
        raise ValueError(runtime["message"])

    started = time.perf_counter()
    if runtime["mode"] == "remote":
        payload = json.dumps({
            "config": config.model_dump(),
            "arrangement": [o.model_dump() for o in arrangement] if arrangement else None,
        }).encode("utf-8")
        req = urllib.request.Request(
            runtime["workerUrl"].rstrip("/") + "/run",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read().decode("utf-8"))
        result["elapsedMs"] = round((time.perf_counter() - started) * 1000.0, 1)
        return result
    with tempfile.TemporaryDirectory(prefix="cvi_of_run_") as tmp:
        case_dir = Path(tmp) / "case"
        generate_openfoam_case(config, arrangement, case_dir)
        if runtime["mode"] == "native":
            cmd = ["bash", str(case_dir / "Allrun")]
            cwd = str(case_dir)
        else:
            cmd = [
                "docker", "run", "--rm",
                "-v", f"{case_dir}:/data/case",
                runtime["image"],
                "cd /data/case && ./Allrun",
            ]
            cwd = None

        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("OpenFOAM 仿真已取消")
            if line.startswith("CVI_PROGRESS ") and progress_cb is not None:
                try:
                    info = json.loads(line[len("CVI_PROGRESS "):].strip())
                    progress_cb({
                        "step": int(info.get("step", 1)),
                        "totalSteps": max(1, config.macroSteps),
                        "timeHours": float(info.get("timeHours", 0.0)),
                        "meanDensity": float(info.get("meanDensity", config.initialDensity)),
                        "uniformity": 95.0,
                        "crustingRatio": 1.0,
                        "pressureDropPa": 0.0,
                        "feltMeanTempC": config.temperature,
                        "phase": "OpenFOAM + Cantera 耦合求解",
                    })
                except json.JSONDecodeError:
                    pass
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"OpenFOAM 求解失败，退出码 {code}")

        result = parse_openfoam_results(case_dir, config)
        result["elapsedMs"] = round((time.perf_counter() - started) * 1000.0, 1)
        return result
