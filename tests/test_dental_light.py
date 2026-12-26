"""Compile the real portrait material function with constant mouth poses in DXC."""

import ast
import re
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "ue5/ActorStudioUE/scripts/studio_dental_light.py"
)
DXC = shutil.which("dxc")


def scalar(token):
    if token.startswith("0x"):
        return struct.unpack(">d", bytes.fromhex(token[2:]))[0]
    return float(token)


@unittest.skipUnless(DXC, "Windows SDK DirectX Shader Compiler not installed")
class DentalLightTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        cls.code = next(
            ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "CODE"
        )

    def factor(
        self,
        *,
        enamel=1,
        mask=1,
        strength=1,
        lateral=1,
        aperture=0,
        gap=1.85,
        depth=1.8,
        width=4.2,
        rotate=False,
        shift=(0, 0, 0),
        arch_depth=2.0,
        x=1.55,
        z=0,
    ):
        # cm, in order: surface, upper lip, lower lip, corners, lower jaw
        points = np.array(
            [
                [x, -depth, z],
                [0, 0, gap / 2],
                [0, 0, -gap / 2],
                [width / 2, -0.25, 0],
                [-width / 2, -0.25, 0],
                [0, -arch_depth, -gap / 2],
            ]
        )
        if rotate:
            points = points[:, [1, 2, 0]]
        vectors = ", ".join(
            "float3(" + ", ".join(str(float(v)) for v in pt) + ")"
            for pt in points + shift
        )
        shader = (
            "float3 dental(float Enamel, float LowerMask, float3 P, float3 Upper,"
            "float3 Lower, float3 LeftCorner, float3 RightCorner, float3 Arch,"
            "float Strength, float Lateral, float Aperture) {" + self.code + "}\n"
            "float3 main(): SV_Target {"
            f"return dental({enamel},{mask},{vectors},{strength},{lateral},{aperture});"
            "}"
        )
        with tempfile.TemporaryDirectory() as folder:
            src = Path(folder, "sample.hlsl")
            src.write_text(shader, encoding="utf-8")
            proc = subprocess.run(
                [
                    DXC,
                    "-T",
                    "ps_6_0",
                    "-E",
                    "main",
                    "-O3",
                    "-Fc",
                    "result.ll",
                    "-Fo",
                    "sample.dxil",
                    src.name,
                ],
                cwd=folder,
                check=False,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            disassembly = Path(folder, "result.ll").read_text(encoding="utf-8")
        # DXC folds the function to three float constants. Read the DXIL values.
        stores = re.findall(
            r"call void @dx\.op\.storeOutput\.f32\([^\n]*?i8 (\d), float ([^)]+)\)",
            disassembly,
        )
        self.assertEqual(sorted(i for i, v in stores), ["0", "1", "2"])
        return np.array([scalar(v) for _, v in sorted(stores)])

    def test_missing_pose_masks_and_bypass_leave_surface_unchanged(self):
        for case in [
            {"width": 0},
            {"arch_depth": 0},
            {"gap": 0},
            {"enamel": 0},
            {"mask": 0, "lateral": 0},
            {"mask": 0, "x": 0.6},
            {"mask": 0, "depth": -0.2},
            {"mask": 0, "strength": 0},
            {"strength": 0},
        ]:
            with self.subTest(case=case):
                np.testing.assert_array_equal(self.factor(**case), np.ones(3))

    def test_aperture_and_depth_preserve_indirect_light(self):
        narrow = self.factor()
        wide = self.factor(gap=2.6)
        shallow = self.factor(depth=0.45)
        self.assertTrue(np.all((narrow > 0) & (narrow < wide) & (wide < 1)))
        self.assertTrue(np.all(shallow > narrow))
        self.assertTrue(np.all(self.factor(strength=1.5) < narrow))

    def test_front_enamel_receives_less_light_beneath_lip(self):
        central = dict(mask=0, x=.24, depth=.72, aperture=1)
        narrow = self.factor(**central, gap=1.55)
        typical = self.factor(**central, gap=2.1)
        tucked = self.factor(**central, gap=2.1, z=.42)
        wide = self.factor(**central, gap=2.72)
        self.assertTrue(np.all((.3 < narrow) & (narrow < tucked) & (tucked < typical)))
        self.assertTrue(np.all((typical < wide) & (.85 < wide) & (wide <= 1)))
        np.testing.assert_allclose(
            tucked, self.factor(**central, gap=2.1, z=-.42, rotate=True, shift=(132, 50, -12)),
            atol=3.e-5,
        )
        # Horizontal pursing must not change a centred incisor on its own.
        np.testing.assert_array_equal(
            self.factor(x=0, aperture=1, width=2.45, mask=0),
            self.factor(x=0, aperture=1, width=5.7, mask=0),
        )

    def test_enamel_falloff_has_an_independent_bypass_and_does_not_stack(self):
        central = dict(mask=0, x=.1, depth=.8)
        baseline = self.factor(**central)
        np.testing.assert_array_equal(baseline, np.ones(3))
        for skip in (dict(enamel=0), dict(strength=0), dict(width=0), dict(arch_depth=0)):
            np.testing.assert_array_equal(self.factor(**central, aperture=1, **skip), baseline)
        mid = self.factor(**central, aperture=.5)
        full = self.factor(**central, aperture=1)
        self.assertTrue(np.all((baseline > mid) & (mid > full)))
        rear = dict(mask=1, depth=2.4, gap=1.61, x=2.1)
        np.testing.assert_array_equal(self.factor(**rear, aperture=1), self.factor(**rear))
        self.assertTrue(np.all(self.factor(**central, aperture=10, gap=1.36) >= .2))

    def test_symmetric_pose_and_world_transform(self):
        left = self.factor(depth=1.0)
        np.testing.assert_allclose(left, self.factor(x=-1.55, depth=1.0), atol=1e-6)
        np.testing.assert_allclose(
            left, self.factor(depth=1.0, rotate=True, shift=(76, -24, 158)), atol=2e-5
        )

    def test_upper_arch_has_its_own_aperture_response(self):
        # The upper arch has zero lower displacement weight, including the
        # visible side crowns where the former shadow stopped completely.
        upper = dict(mask=0, depth=0.92, x=1.6)
        baseline = self.factor(**upper, lateral=0)
        narrow = self.factor(**upper)
        wide = self.factor(**upper, gap=2.7)
        frontal = self.factor(**upper, width=5.7)
        np.testing.assert_array_equal(baseline, np.ones(3))
        self.assertTrue(np.all((narrow > .1) & (narrow < wide) & (wide < baseline)))
        self.assertTrue(np.all(narrow < frontal))
        self.assertTrue(np.all(narrow < self.factor(**upper, lateral=.5)))
        np.testing.assert_allclose(narrow, self.factor(mask=0, depth=.92, x=-1.6), atol=1e-6)
        np.testing.assert_allclose(
            narrow, self.factor(**upper, rotate=True, shift=(10, -28, 134)), atol=2e-5
        )

    def test_pucker_does_not_dim_front_or_reapply_deep_shadow(self):
        for x in (-.76, 0, .76):
            pose = dict(width=2.45, x=x, depth=1.9, mask=.12)
            np.testing.assert_array_equal(self.factor(**pose), self.factor(**pose, lateral=0))
        rear = dict(mask=1, depth=2.4, gap=1.61, x=2.1)
        prior = self.factor(**rear, lateral=0)
        self.assertAlmostEqual(prior[1], .073 * (1. - .035 * (1. - .073)), places=5)
        new = self.factor(**rear)
        self.assertTrue(np.all((new < prior) & (new > .6 * prior)))
        np.testing.assert_array_equal(self.factor(**rear, enamel=0), np.ones(3))

    def test_crown_light_moves_continuously_across_the_arch(self):
        locations = np.linspace(.75, 2.1, 15)
        light = np.array([self.factor(x=x, depth=.75, mask=0)[1] for x in locations])
        self.assertTrue(np.all(np.diff(light) <= 1.e-5))
        self.assertLess(np.max(abs(np.diff(light))), .15)
        self.assertGreater(light[-1], .35)
        self.assertLess(light[-1], .8)
