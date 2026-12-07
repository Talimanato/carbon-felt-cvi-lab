import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
import numpy as np

from backend.cvi_sim.config import AssemblyPart, Config
from backend.cvi_sim.em3d_bridge import compute_3d_em_field, generate_elmer_sif
from backend.cvi_sim.field_store import FieldArtifactStore
from backend.cvi_sim.openfoam_engine import (
    create_openfoam_case_archive,
    detect_openfoam_runtime,
    fiber_orientation_tensor,
    generate_openfoam_case,
    parse_openfoam_results,
)


class TestP1OpenFoamAndArtifacts(unittest.TestCase):
    def test_fiber_orientation_tensors_are_symmetric_and_physical(self) -> None:
        x = np.array([1.0, 0.0, 0.70710678])
        y = np.zeros(3)
        z = np.array([0.0, 1.0, 0.70710678])

        iso = fiber_orientation_tensor("isotropic", x, y, z, 2.0, 0.5)
        np.testing.assert_allclose(iso[:, [0, 3, 5]], 1.0)

        planar = fiber_orientation_tensor("planar-xy", x, y, z, 2.0, 0.5)
        np.testing.assert_allclose(planar[:, 0], 2.0)
        np.testing.assert_allclose(planar[:, 3], 0.5)
        np.testing.assert_allclose(planar[:, 5], 2.0)

        cyl = fiber_orientation_tensor("cylindrical-radial", x, y, z, 3.0, 1.0)
        # At (1,0,0): xx=k_r=3, zz=k_t=1, xz=0
        self.assertAlmostEqual(cyl[0, 0], 3.0, places=5)
        self.assertAlmostEqual(cyl[0, 5], 1.0, places=5)
        self.assertAlmostEqual(cyl[0, 2], 0.0, places=5)
        # At (0,0,1): xx=k_t=1, zz=k_r=3, xz=0
        self.assertAlmostEqual(cyl[1, 0], 1.0, places=5)
        self.assertAlmostEqual(cyl[1, 5], 3.0, places=5)
        # At 45 deg: trace is invariant (3 + 1 = 4) and off-diagonal xz = (3-1)*0.5 = 1
        self.assertAlmostEqual(cyl[2, 0] + cyl[2, 5], 4.0, places=4)
        self.assertAlmostEqual(cyl[2, 2], 1.0, places=4)

    def test_openfoam_case_generation_and_tarball_export(self) -> None:
        part = AssemblyPart(
            id="shroud-1",
            label="石墨导流筒",
            role="shroud",
            material="graphite",
            emissivity=0.9,
            fiberOrientation="cylindrical-radial",
            triangles=[0, 0, 0, 100, 0, 0, 0, 100, 0],
        )
        cfg = Config(
            solverEngine="openfoam-cantera",
            radiationModel="fvDOM",
            fiberOrientation="planar-xy",
            heatingMode="induction",
            em3dEnabled=True,
            openfoamParallelProcs=4,
            openfoamMeshTargetCells=300_000,
            assemblyParts=[part],
        )
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp) / "case"
            manifest = generate_openfoam_case(cfg, None, case_dir)
            self.assertEqual(manifest["radiationModel"], "fvDOM")
            self.assertEqual(manifest["parallelProcs"], 4)
            self.assertIn("porousFelt", manifest["stls"])
            self.assertIn("shroud_1", manifest["stls"])

            # Verify essential OpenFOAM & Elmer files exist and contain expected keywords
            self.assertTrue((case_dir / "system" / "blockMeshDict").is_file())
            self.assertTrue((case_dir / "system" / "snappyHexMeshDict").is_file())
            self.assertTrue((case_dir / "system" / "decomposeParDict").is_file())
            self.assertTrue((case_dir / "constant" / "radiationProperties").is_file())
            self.assertIn("fvDOM", (case_dir / "constant" / "radiationProperties").read_text())
            self.assertTrue((case_dir / "constant" / "cviProperties").is_file())
            self.assertTrue((case_dir / "0" / "Qem").is_file())
            self.assertTrue((case_dir / "elmer" / "case.sif").is_file())
            self.assertTrue((case_dir / "Allrun").is_file())

        # Verify tarball archive round-trip
        tar_bytes = create_openfoam_case_archive(cfg, None)
        self.assertGreater(len(tar_bytes), 1000)
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tar:
            names = tar.getnames()
            self.assertTrue(any(n.endswith("system/snappyHexMeshDict") for n in names))
            self.assertTrue(any(n.endswith("Allrun") for n in names))

    def test_em3d_biot_savart_and_elmer_sif(self) -> None:
        cfg = Config(heatingMode="induction", coilCurrent=400.0, coilFrequency=25.0)
        pts = np.array([[0.0, 0.0, 0.0], [0.22, 0.0, 0.0], [0.22, 0.2, 0.0]], dtype=np.float64)
        sigma = np.array([1500.0, 65000.0, 65000.0], dtype=np.float64)
        res = compute_3d_em_field(cfg, pts, sigma)
        self.assertGreater(res["total_power_w"], 0.0)
        # Outer conductive susceptor/felt has higher induced Joule heat than center axis (r=0)
        self.assertGreater(res["q_em_w_m3"][1], res["q_em_w_m3"][0])
        with tempfile.TemporaryDirectory() as tmp:
            sif = generate_elmer_sif(cfg, Path(tmp) / "case.sif")
            self.assertIn("WhitneyAVHarmonicSolver", sif.read_text())

    def test_parse_openfoam_results_synthetic_directory(self) -> None:
        cfg = Config(solverEngine="openfoam-cantera", hours=80.0)
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "postProcessing").mkdir(parents=True)
            (case_dir / "postProcessing" / "cvi_summary.json").write_text(
                json.dumps({"engine": "openfoam-cantera", "timeHours": 80.0, "cells": 240000}),
                encoding="utf-8",
            )
            (case_dir / "8").mkdir()
            (case_dir / "8" / "rhoFelt").write_text(
                "internalField nonuniform List<scalar>\n4\n(\n720\n700\n690\n680\n);\n",
                encoding="utf-8",
            )
            sim = parse_openfoam_results(case_dir, cfg)
            self.assertEqual(sim["engine"], "openfoam-cantera")
            self.assertAlmostEqual(sim["frames"][-1]["mean"], 0.6975, places=3)
            self.assertEqual(sim["diagnostics"]["meshStats"]["cells"], 240000)

        runtime = detect_openfoam_runtime()
        self.assertIn("available", runtime)
        self.assertIn("mode", runtime)

    def test_lossless_field_artifact_store_slice_line_and_vtu(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = FieldArtifactStore(root=Path(tmp))
            nz, ny, nx = 8, 12, 8
            y_grad = np.linspace(0.2, 1.4, ny, dtype=np.float32)
            density = np.broadcast_to(y_grad[None, :, None], (nz, ny, nx)).copy()
            temp = np.full((nz, ny, nx), 1050.0, dtype=np.float32)

            art_id = store.save_artifact(
                diameter_mm=600.0,
                height_mm=900.0,
                stage_times=[0.0, 100.0],
                fields_by_name={"density": [density * 0.5, density], "temperature": [temp, temp]},
            )
            meta = store.get_meta(art_id)
            self.assertEqual(meta["shape"], [nx, ny, nz])
            self.assertEqual(meta["fields"], ["density", "temperature"])

            sl = store.extract_slice(art_id, "density", axis="xy", offset=0.0, stage=-1)
            self.assertEqual(sl["rows"], ny)
            self.assertEqual(sl["cols"], nx)
            self.assertAlmostEqual(sl["min"], 0.2, places=3)
            self.assertAlmostEqual(sl["max"], 1.4, places=3)

            line = store.extract_line(art_id, "density", (0.0, -400.0, 0.0), (0.0, 400.0, 0.0), samples=20, stage=-1)
            self.assertEqual(len(line["values"]), 20)
            self.assertGreater(line["values"][-1], line["values"][0])

            vtu = store.build_vtu_bytes(art_id, stage=-1)
            self.assertIn(b"<VTKFile", vtu)
            self.assertIn(b'Name="density"', vtu)


if __name__ == "__main__":
    unittest.main()
