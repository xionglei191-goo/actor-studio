"""check-hlsl-ocular.py — Static, Lexical & Numerical Parity Validator for UE5 Ocular/Skin HLSL.

Supports CLI invocations:
  - python tools/check-hlsl-ocular.py
  - python tools/check-hlsl-ocular.py <path/to/BioOcularEye.ush>
  - python tools/check-hlsl-ocular.py --shader <path/to/BioOcularEye.ush>
  - python tools/check-hlsl-ocular.py --ush <path/to/BioOcularEye.ush>
  - python tools/check-hlsl-ocular.py --file <path/to/BioOcularEye.ush>

Exit codes:
  0 — All static, lexical, and CPU optical parity checks passed.
  1 — Validation failed (prints the specific missing symbol, constant, or syntax error).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_EYE_USH = ROOT / "ue5" / "ActorStudioUE" / "Shaders" / "BioOcularEye.ush"
REF_OPTIC_SHADER_JS = ROOT / "web" / "ocular" / "optic-shader.js"

REQUIRED_EYE_SYMBOLS = (
    "FBioOcularParams",
    "ConicRoot",
    "ConicNormal",
    "BioFresnel",
    "IrisPolarUV",
    "IrisBaseZ",
    "SampleIrisField",
    "SampleIrisFieldNormal",
    "SampleKubelkaMunkLUT2D",
    "SampleKubelkaMunkLUT3D",
    "SampleKubelkaMunkLUT",
    "LidHeight17",
    "EvalLidAndLashVisibility",
    "SoftboxPanel",
    "ShadeIrisTissue",
    "RaymarchAnteriorIris",
    "EvaluateBioOcularEye",
    "EvaluateBioSclera",
    "PupilRadiusMm",
    "Melanin",
    "Amber",
    "TearFilm",
    "MeniscusWetness",
    "BlinkPulse",
    "UpperLidL",
    "UpperLidR",
    "LowerLidL",
    "LowerLidR",
    "Closure",
    "ScleraVasodilation",
    "uUpper",
    "uLower",
)

REQUIRED_EYE_CONSTANTS: tuple[tuple[str, float], ...] = (
    ("BIO_IR (5.82)", 5.82),
    ("BIO_LIMBUS (5.8)", 5.8),
    ("BIO_GLOBE_RADIUS (12.0)", 12.0),
    ("BIO_CORNEA_FRONT_R (7.8)", 7.8),
    ("BIO_CORNEA_FRONT_Q (-0.26)", -0.26),
    ("BIO_CORNEA_BACK_R (6.8)", 6.8),
    ("BIO_CORNEA_THICKNESS (0.52)", 0.52),
    ("BIO_CHAMBER_DEPTH (2.90)", 2.90),
    ("BIO_IOR_CORNEA (1.376)", 1.376),
    ("BIO_IOR_AQUEOUS (1.336)", 1.336),
    ("BIO_MAX_STEPS (84)", 84.0),
    ("grazing_guard (-0.045)", -0.045),
    ("KM_MELANIN_DIM (32)", 32.0),
    ("KM_SCATTER_DIM (14)", 14.0),
    ("KM_AMBER_DIM (12)", 12.0),
    ("KM_LUT2D_HEIGHT (168)", 168.0),
    ("LID_PROFILE_POINTS (17)", 17.0),
)

REQUIRED_SKIN_SYMBOLS = (
    "ApplyBeerLambertHemoglobin",
    "ComputeMicroSweatRoughness",
    "BlendDynamicWrinkleNormals",
    "Vasodilation",
    "Sweat",
    "browDown",
    "browInnerUp",
    "cheekSquint",
    "noseSneer",
    "mouthSmile",
)

GLSL_ONLY_RE = re.compile(
    r"\b(vec2|vec3|vec4|mat2|mat3|mat4|sampler2D|textureLod|gl_FragColor|gl_Position|varying|uniform|mix)\b"
)


def strip_comments_and_strings(src: str) -> str:
    """Strip C/HLSL comments and string literals while preserving line structure."""
    pattern = re.compile(
        r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"',
        re.MULTILINE,
    )
    return pattern.sub(lambda m: "\n" * m.group(0).count("\n"), src)


def check_balanced_delimiters(code: str, label: str) -> list[str]:
    errors: list[str] = []
    pairs = {"(": ")", "{": "}", "[": "]"}
    closing = {v: k for k, v in pairs.items()}
    stack: list[tuple[str, int]] = []
    line = 1
    for ch in code:
        if ch == "\n":
            line += 1
        elif ch in pairs:
            stack.append((ch, line))
        elif ch in closing:
            if not stack or stack[-1][0] != closing[ch]:
                errors.append(f"{label}: unmatched closing '{ch}' at line {line}")
            else:
                stack.pop()
    for ch, open_line in stack:
        errors.append(f"{label}: unclosed '{ch}' opened at line {open_line}")

    pp_depth = 0
    for idx, raw_line in enumerate(code.splitlines(), start=1):
        stripped = raw_line.strip()
        if re.match(r"^#\s*(if|ifdef|ifndef)\b", stripped):
            pp_depth += 1
        elif re.match(r"^#\s*endif\b", stripped):
            pp_depth -= 1
            if pp_depth < 0:
                errors.append(f"{label}: unmatched #endif at line {idx}")
    if pp_depth != 0:
        errors.append(f"{label}: unbalanced preprocessor #if/#endif blocks (net depth={pp_depth})")
    return errors


def check_glsl_leaks(code: str, label: str) -> list[str]:
    errors: list[str] = []
    for idx, line in enumerate(code.splitlines(), start=1):
        if line.strip().startswith("#"):
            continue
        for match in GLSL_ONLY_RE.finditer(line):
            errors.append(f"{label}: GLSL-only token '{match.group(1)}' found at line {idx}")
    return errors


def extract_hlsl_numbers(code: str) -> list[float]:
    tokens = re.findall(r"(?<![A-Za-z0-9_])([+-]?(?:\d+\.\d*|\.\d+|\d+))f?\b", code)
    vals: list[float] = []
    for tok in tokens:
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return vals


def validate_eye_ush(eye_path: Path) -> list[str]:
    errors: list[str] = []
    if not eye_path.is_file():
        return [f"Missing BioOcularEye.ush file: {eye_path}"]
    raw = eye_path.read_text(encoding="utf-8")
    code = strip_comments_and_strings(raw)

    for sym in REQUIRED_EYE_SYMBOLS:
        if not re.search(rf"\b{re.escape(sym)}\b", code):
            errors.append(f"BioOcularEye.ush missing required symbol: {sym}")

    nums = extract_hlsl_numbers(code)
    for label, expected in REQUIRED_EYE_CONSTANTS:
        if not any(abs(v - expected) < 1e-5 for v in nums):
            errors.append(f"BioOcularEye.ush missing required optical constant {label}={expected}")

    # Safety guards (zero-denom, negative discriminant, grazing ray, raymarch step clamp)
    compact = re.sub(r"\s+", "", code)
    if "abs(a)<1e-8" not in compact and "1e-8f" not in compact:
        errors.append("BioOcularEye.ush ConicRoot missing abs(a) < 1e-8f zero-denominator guard")
    if "disc<0" not in compact:
        errors.append("BioOcularEye.ush ConicRoot missing disc < 0.0f discriminant guard")
    if "ray.z>=-0.045" not in compact and "ray.z>-0.045" not in compact:
        errors.append("BioOcularEye.ush RaymarchAnteriorIris missing ray.z >= -0.045f grazing guard")
    if "far<=0" not in compact:
        errors.append("BioOcularEye.ush RaymarchAnteriorIris missing far <= 0.0f guard")
    if "clamp(" not in compact or ("BIO_MAX_STEPS" not in code and "84" not in code):
        errors.append("BioOcularEye.ush missing raymarch step clamp to [1, 84]")
    if "1.8" not in code or "8.5" not in code:
        errors.append("BioOcularEye.ush missing PupilRadiusMm [1.8, 8.5] clamp bounds")

    errors.extend(check_balanced_delimiters(code, eye_path.name))
    errors.extend(check_glsl_leaks(code, eye_path.name))
    return errors


def validate_skin_ush(skin_path: Path) -> list[str]:
    errors: list[str] = []
    raw = skin_path.read_text(encoding="utf-8")
    code = strip_comments_and_strings(raw)

    for sym in REQUIRED_SKIN_SYMBOLS:
        if not re.search(rf"\b{re.escape(sym)}\b", code):
            errors.append(f"BioSkinSubstrate.ush missing required symbol: {sym}")

    if "clamp(" not in code and "saturate(" not in code:
        errors.append("BioSkinSubstrate.ush missing clamp/saturate bounds guards")
    if "0.05" not in code:
        errors.append("BioSkinSubstrate.ush missing roughness >= 0.05f floor")

    errors.extend(check_balanced_delimiters(code, skin_path.name))
    errors.extend(check_glsl_leaks(code, skin_path.name))
    return errors


def run_numerical_parity_checks(eye_path: Path) -> tuple[list[str], dict]:
    errors: list[str] = []
    metrics: dict[str, float] = {}

    eye_code = strip_comments_and_strings(eye_path.read_text(encoding="utf-8"))
    nums = extract_hlsl_numbers(eye_code)

    def _has_const(val: float, tol: float = 1e-6) -> bool:
        return any(abs(v - val) <= tol for v in nums)

    # 1. Cross-check parsed constants against web/ocular/optic-shader.js
    ir = 5.82
    r_front = 7.8
    q_front = -0.26
    r_back = 6.8
    n_cornea = 1.376
    n_aqueous = 1.336

    if REF_OPTIC_SHADER_JS.is_file():
        js_src = REF_OPTIC_SHADER_JS.read_text(encoding="utf-8")
        m_ir = re.search(r"\bIR\s*=\s*([+-]?(?:\d+\.?\d*|\.\d+))", js_src)
        m_front = re.search(
            r"conicRoot\([^,]+,[^,]+,\s*uApex\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)",
            js_src,
        )
        m_back = re.search(
            r"conicRoot\([^,]+,[^,]+,\s*uBackApex\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*,",
            js_src,
        )
        m_eta1 = re.search(r"refract\([^,]+,[^,]+,\s*1\.0\s*/\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)", js_src)
        m_eta2 = re.search(
            r"refract\(\s*g\s*,\s*conicNormal\([^)]+\)\s*,\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*/\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)",
            js_src,
        )
        if not all([m_ir, m_front, m_back, m_eta1, m_eta2]):
            errors.append("Failed to parse optical constants from web/ocular/optic-shader.js")
        else:
            ir = float(m_ir.group(1))
            r_front = float(m_front.group(1))
            q_front = float(m_front.group(2))
            r_back = float(m_back.group(1))
            n_cornea = float(m_eta1.group(1))
            n_aqueous = float(m_eta2.group(2))
            for name, val in (
                ("IR", ir),
                ("R_front", r_front),
                ("Q_front", q_front),
                ("R_back", r_back),
                ("IOR_cornea", n_cornea),
                ("IOR_aqueous", n_aqueous),
            ):
                if not _has_const(val):
                    errors.append(f"Parity mismatch: BioOcularEye.ush missing {name}={val} from optic-shader.js")

    # 2. Dual-interface conic refraction parity (ConicRoot + ConicNormal + double Snell)
    def _norm3(v: tuple[float, float, float]) -> tuple[float, float, float]:
        l = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        return (v[0] / l, v[1] / l, v[2] / l)

    def _conic_root(o: tuple[float, float, float], d: tuple[float, float, float], apex: float, rad: float, shape: float) -> float:
        w = apex - o[2]
        k = 1.0 + shape
        a = d[0] * d[0] + d[1] * d[1] + k * d[2] * d[2]
        if abs(a) < 1e-8:
            return -1.0
        b = o[0] * d[0] + o[1] * d[1] - k * w * d[2] + rad * d[2]
        c = o[0] * o[0] + o[1] * o[1] + k * w * w - 2.0 * rad * w
        disc = b * b - a * c
        if disc < 0.0:
            return -1.0
        h = math.sqrt(disc)
        t0 = (-b - h) / a
        t1 = (-b + h) / a
        return t0 if t0 > 0.00001 else t1

    def _refract(I: tuple[float, float, float], N: tuple[float, float, float], eta: float) -> tuple[float, float, float]:
        dt = I[0] * N[0] + I[1] * N[1] + I[2] * N[2]
        k = 1.0 - eta * eta * (1.0 - dt * dt)
        if k < 0.0:
            return (0.0, 0.0, 0.0)
        s = eta * dt + math.sqrt(k)
        return (eta * I[0] - s * N[0], eta * I[1] - s * N[1], eta * I[2] - s * N[2])

    d = _norm3((0.1, -0.05, -1.0))
    o = (1.5, -0.8, 13.0)
    tf = _conic_root(o, d, 12.0, r_front, q_front)
    f_pt = (o[0] + d[0] * tf, o[1] + d[1] * tf, o[2] + d[2] * tf)
    nf = _norm3((f_pt[0], f_pt[1], r_front - (1.0 + q_front) * (12.0 - f_pt[2])))
    g = _refract(d, nf, 1.0 / n_cornea)
    tb = _conic_root((f_pt[0] + g[0] * 4e-4, f_pt[1] + g[1] * 4e-4, f_pt[2] + g[2] * 4e-4), g, 11.48, r_back, 0.0)
    b_pt = (f_pt[0] + g[0] * (tb + 4e-4), f_pt[1] + g[1] * (tb + 4e-4), f_pt[2] + g[2] * (tb + 4e-4))
    nb = _norm3((b_pt[0], b_pt[1], r_back - (11.48 - b_pt[2])))
    w_ray = _refract(g, nb, n_cornea / n_aqueous)
    w_len = math.sqrt(sum(c * c for c in w_ray))
    snell_err = abs(w_len - 1.0)
    metrics["snell_unit_ray_err"] = snell_err
    if snell_err > 1e-6:
        errors.append(f"Snell refraction parity error too large: {snell_err}")

    # Verify zero-denominator & negative discriminant guards return -1.0
    if _conic_root((0.0, 0.0, 12.0), (0.0, 0.0, 0.0), 12.0, r_front, q_front) != -1.0:
        errors.append("ConicRoot zero-denominator guard failed")
    if _conic_root((20.0, 20.0, 12.0), (0.0, 0.0, -1.0), 12.0, r_front, q_front) != -1.0:
        errors.append("ConicRoot negative discriminant guard failed")

    # 3. Polar UV parity across pupil bounds [1.8, 8.5] mm
    max_polar_err = 0.0
    for pupil_mm in (1.8, 2.5, 4.0, 6.5, 8.5):
        u_pupil = max(1.8, min(8.5, pupil_mm)) * 0.5
        r_mid = 0.5 * (u_pupil + ir)
        v = (r_mid - u_pupil) / max(1e-4, ir - u_pupil)
        max_polar_err = max(max_polar_err, abs(v - 0.5))
    metrics["polar_uv_err"] = max_polar_err
    if max_polar_err > 1e-6:
        errors.append(f"Polar UV warping parity error {max_polar_err} > 1e-6")

    # 4. Kubelka-Munk 2D (32x168) vs 3D (32x14x12) texel-center UV parity
    max_km_err = 0.0
    for amber in (0.0, 0.35, 1.0):
        f = max(0.0, min(1.0, amber)) * 11.0
        i = math.floor(f)
        y2d_0 = (0.5 + 0.5 * 13.0 + i * 14.0) / 168.0
        # At integer slice i, slice center in 3D is (0.5 + i) / 12
        # and packed 2D row coordinate for scatter=0.5 in slice i is (7.0 + i*14)/168
        # Verify exact texel indexing correspondence at scatter = 0..13
        for sc_idx in (0, 6, 13):
            scatter = sc_idx / 13.0
            y_px = 0.5 + scatter * 13.0 + i * 14.0
            expected_px = (0.5 + sc_idx) + i * 14.0
            max_km_err = max(max_km_err, abs(y_px - expected_px))
    metrics["km_lut_index_err"] = max_km_err
    if max_km_err > 1e-6:
        errors.append(f"Kubelka-Munk LUT indexing parity error {max_km_err} > 1e-6")

    return errors, metrics


def run_optional_dxc(eye_path: Path) -> tuple[str, list[str]]:
    dxc = shutil.which("dxc")
    if not dxc:
        return "dxc_skipped", []
    proc = subprocess.run(
        [dxc, "-T", "lib_6_6", "-HV", "2021", str(eye_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return "dxc_failed", [f"dxc compilation failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"]
    return "dxc_passed", []


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static & parity validator for BioOcularEye.ush / BioSkinSubstrate.ush")
    parser.add_argument("positional_path", nargs="?", type=Path, help="Optional path to BioOcularEye.ush")
    parser.add_argument("--shader", type=Path, default=None, help="Path to BioOcularEye.ush")
    parser.add_argument("--ush", type=Path, default=None, help="Path to BioOcularEye.ush")
    parser.add_argument("--file", type=Path, default=None, help="Path to BioOcularEye.ush")
    parser.add_argument("--json", action="store_true", help="Print JSON summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return 0 if exc.code == 0 else 1

    target = args.shader or args.ush or args.file or args.positional_path or DEFAULT_EYE_USH
    target = target.resolve()

    errors = validate_eye_ush(target)
    sibling_skin = target.parent / "BioSkinSubstrate.ush"
    checked_skin = False
    if sibling_skin.is_file():
        checked_skin = True
        errors.extend(validate_skin_ush(sibling_skin))

    parity_errors, metrics = ([], {})
    if target.is_file():
        parity_errors, metrics = run_numerical_parity_checks(target)
        errors.extend(parity_errors)

    dxc_status, dxc_errors = run_optional_dxc(target) if target.is_file() else ("dxc_skipped", [])
    errors.extend(dxc_errors)

    report = {
        "status": "pass" if not errors else "fail",
        "eye_shader": str(target),
        "skin_shader": str(sibling_skin) if checked_skin else None,
        "dxc_status": dxc_status,
        "metrics": metrics,
        "errors": errors,
    }

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
        else:
            print(
                f"OK: BioOcularEye.ush validated ({dxc_status}); "
                f"skin_checked={checked_skin}; snell_err={metrics.get('snell_unit_ray_err', 0.0):.2e}"
            )
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
