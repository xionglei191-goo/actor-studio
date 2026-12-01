"""Generate 3 compact, zero-base64 plain-Python Colab parts reusing existing Drive Phase 3B assets."""
from __future__ import annotations

import ast
import base64
import io
import json
from pathlib import Path
import re
import tempfile
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REFS_DIR = Path(r"C:\Users\Administrator\.gemini\antigravity\brain\355e7d0e-503d-4b6a-a1ab-1fd364d9a197\browser_sandbox\references")


def _strip_docstrings(src: str) -> str:
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
                if not node.body:
                    node.body.append(ast.Pass())
    return ast.unparse(tree)


def main() -> None:
    # 1. Verify regex extraction against local copy of run_phase3b_colab_cell.py
    p3b_file = ROOT / "assets" / "v9" / "run_phase3b_colab_cell.py"
    assert p3b_file.is_file(), f"Missing {p3b_file}"
    m = re.search(r'pkg\s*=\s*base64\.b64decode\("([A-Za-z0-9+/=]+)"\)', p3b_file.read_text(encoding="utf-8"))
    assert m is not None, "Could not locate pkg base64 in run_phase3b_colab_cell.py"
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(m.group(1)))) as zf:
        names = set(zf.namelist())
        for req in ("physics/muscle_atlas.py", "physics/neural_soft_tissue.py", "physics/inverse_muscle_fit.py", "cloud/guard.py"):
            assert req in names, f"Missing {req} in Phase 3B bundle"

    s_micro = _strip_docstrings((ROOT / "physics" / "spontaneous_micro.py").read_text(encoding="utf-8"))
    s_train = _strip_docstrings((ROOT / "training" / "train_v10_dual_pathway.py").read_text(encoding="utf-8"))
    # Remove CLI __main__ block from s_train to save tokens
    train_tree = ast.parse(s_train)
    train_tree.body = [
        n for n in train_tree.body
        if not (isinstance(n, ast.If) and isinstance(n.test, ast.Compare) and "__main__" in ast.unparse(n.test))
    ]
    s_train = ast.unparse(train_tree)

    # Split s_train cleanly at top-level statements into two halves (~14KB each)
    half_idx = len(train_tree.body) // 2 + 1
    mod_a = ast.Module(body=train_tree.body[:half_idx], type_ignores=[])
    mod_b = ast.Module(body=train_tree.body[half_idx:], type_ignores=[])
    s_train_a = ast.unparse(mod_a)
    s_train_b = ast.unparse(mod_b)

    part1 = textwrap.dedent('''\
        #@title Actor Studio V10 · Dual-Pathway 60Hz Spontaneous Micro-Expression Trainer (Zero-Waste A100)
        from pathlib import Path
        import os, sys, re, base64, hashlib, io, zipfile, json, shutil, time, traceback
        import torch
        from google.colab import drive, runtime

        t_boot = time.perf_counter()
        assert torch.cuda.is_available(), "No GPU detected! Select A100/L4 GPU in Runtime -> Change runtime type."
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        print(f"[V10 Boot] GPU={gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)

        drive.mount('/content/drive', force_remount=False)
        storage = Path('/content/drive/MyDrive/colab/actor-studio-v9')
        assert storage.is_dir(), f"Missing Drive folder {storage}"

        root = Path('/content/actor-studio-v10')
        root.mkdir(exist_ok=True, parents=True)
        p3b_py = (storage / 'run_phase3b_colab_cell.py').read_text(encoding='utf-8')
        m_pkg = re.search(r'pkg\\s*=\\s*base64\\.b64decode\\("([A-Za-z0-9+/=]+)"\\)', p3b_py)
        assert m_pkg is not None, "Could not extract base physics bundle from run_phase3b_colab_cell.py"
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(m_pkg.group(1)))) as zf:
            zf.extractall(root)
        (root / 'cloud' / '__init__.py').write_text('', encoding='utf-8')
        (root / 'training').mkdir(exist_ok=True, parents=True)
        (root / 'training' / '__init__.py').write_text('', encoding='utf-8')
        os.chdir(root)
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        (root / 'physics' / 'spontaneous_micro.py').write_text(
    ''') + repr(s_micro + "\n") + ", encoding='utf-8')\n"

    part2 = "(root / 'training' / 'train_v10_dual_pathway.py').write_text(\n" + repr(s_train_a + "\n")

    runner_tail = textwrap.dedent('''\
        from cloud import guard
        http, identity = guard.credentials()
        bal0, rate0 = guard.usage(http)
        print(f"[V10 Guard] Verified account={identity} | balance={bal0:.2f} CCU | rate={rate0:.2f} CCU/hr", flush=True)
        meter = guard.Meter(http, storage)
        meter.start()

        AUTO_UNASSIGN = True
        try:
            model_dir = storage / 'models'
            out_3b = storage / 'models_3b'
            out_v10 = Path('/content/out_v10')
            out_v10.mkdir(exist_ok=True, parents=True)
            drive_v10 = storage / 'models_v10'
            drive_v10.mkdir(exist_ok=True, parents=True)

            local_models = Path('/content/v9_models')
            local_models.mkdir(exist_ok=True, parents=True)
            for src_dir in (model_dir, out_3b):
                if src_dir.is_dir():
                    for name in ('v9-soft-tissue-field.pt', 'v9-soft-tissue-field.onnx', 'v9-soft-tissue-basis.npz', 'v9-inverse-muscle-encoder.pt'):
                        sp = src_dir / name
                        if sp.is_file() and not (local_models / name).is_file():
                            shutil.copy2(sp, local_models / name)
            prev_zip = storage / 'Actor_Studio_v9_Full_3A_3B_Result.zip'
            if (not (local_models / 'v9-soft-tissue-field.pt').is_file() or not (local_models / 'v9-inverse-muscle-encoder.pt').is_file()) and prev_zip.is_file():
                with zipfile.ZipFile(prev_zip) as zf:
                    for name in ('v9-soft-tissue-field.pt', 'v9-soft-tissue-field.onnx', 'v9-soft-tissue-basis.npz', 'v9-inverse-muscle-encoder.pt'):
                        if name in zf.namelist() and not (local_models / name).is_file():
                            zf.extract(name, local_models)
            assert (local_models / 'v9-soft-tissue-field.pt').is_file(), "Missing v9-soft-tissue-field.pt on Drive!"

            arkit_src = storage / 'arkit51-to-colab-80k-surf.npz'
            assert arkit_src.is_file(), "Missing arkit51-to-colab-80k-surf.npz on Drive!"
            arkit_map = Path('/content/arkit51-to-colab-80k-surf.npz')
            shutil.copy2(arkit_src, arkit_map)

            prepared_local = Path('/content/prepared_3b')
            if not (prepared_local / 'manifest.json').is_file():
                zip_cand = storage / 'prepared_3b.zip'
                if zip_cand.is_file():
                    t_unz = time.perf_counter()
                    with zipfile.ZipFile(zip_cand) as zf:
                        zf.extractall(prepared_local)
                    print(f"[V10 Data] Extracted prepared_3b.zip to local NVMe in {time.perf_counter()-t_unz:.2f}s", flush=True)
                else:
                    for cand in (storage / 'prepared', Path('/content/drive/MyDrive/colab/actor-studio/prepared')):
                        if (cand / 'manifest.json').is_file():
                            prepared_local = cand
                            break
            assert (prepared_local / 'manifest.json').is_file(), "Missing prepared_3b.zip on Drive!"

            if not (local_models / 'v9-inverse-muscle-encoder.pt').is_file():
                from physics.inverse_muscle_fit import train_inverse_muscle_fitter
                train_inverse_muscle_fitter(local_models, arkit_map, prepared_local, local_models, steps=1400, batch_size=256)

            from training.train_v10_dual_pathway import train_v10_dual_pathway
            v10_rep = train_v10_dual_pathway(
                model_dir=local_models,
                arkit_map_npz=arkit_map,
                prepared_dir=prepared_local,
                out_dir=out_v10,
                inv_encoder_pt=local_models / 'v9-inverse-muscle-encoder.pt',
                steps=8500,
                batch_size=128,
                seq_len=96,
                lr=9.5e-4,
                d_model=384,
                n_layers=6,
                use_compile=True,
                meter_callback=meter.tick,
            )

            ccu_spent = round(float(meter.tick()), 4)
            bal_end, rate_end = guard.usage(http)
            local_zip = Path('/content/Actor_Studio_v10_DualPath_60Hz_Result.zip')
            sha_map = {}
            with zipfile.ZipFile(local_zip, 'w', zipfile.ZIP_DEFLATED) as z:
                for name in ('v10-dualpath-60hz.onnx', 'v10-dualpath-60hz.pt', 'v10-dualpath-metrics.json'):
                    fp = out_v10 / name
                    assert fp.is_file(), f"Missing output {fp}"
                    shutil.copy2(fp, drive_v10 / name)
                    sha_map[name] = hashlib.sha256(fp.read_bytes()).hexdigest()
                    z.write(fp, name)
                receipt = {
                    'version': 'V10-DualPath-60Hz',
                    'gpu': gpu_name,
                    'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    'total_wall_s': round(time.perf_counter() - t_boot, 2),
                    'ccu_balance_start': round(bal0, 4),
                    'ccu_balance_end': round(bal_end, 4),
                    'ccu_spent_session': round(max(0.0, bal0 - bal_end), 4),
                    'ccu_meter_upper_bound': ccu_spent,
                    'hourly_rate_ccu': round(rate_end, 4),
                    'files_sha256': sha_map,
                    'metrics': v10_rep,
                }
                rec_json = json.dumps(receipt, indent=2)
                (drive_v10 / 'v10-colab-receipt.json').write_text(rec_json, encoding='utf-8')
                z.writestr('v10-colab-receipt.json', rec_json)

            drive_zip = storage / 'Actor_Studio_v10_DualPath_60Hz_Result.zip'
            shutil.copy2(local_zip, drive_zip)
            zip_sha = hashlib.sha256(drive_zip.read_bytes()).hexdigest()
            assert zip_sha == hashlib.sha256(local_zip.read_bytes()).hexdigest(), "Drive ZIP SHA mismatch!"
            (storage / 'Actor_Studio_v10_DualPath_60Hz_Result.sha256').write_text(zip_sha, encoding='utf-8')

            print("=== V10 COLAB TRAINING COMPLETE & VERIFIED ON DRIVE ===", flush=True)
            print("DRIVE_ZIP:", drive_zip, "| SHA256:", zip_sha, flush=True)
            print(json.dumps(receipt, indent=2), flush=True)

            drive.flush_and_unmount()
            print("[V10 Guard] Google Drive flushed & unmounted cleanly. Releasing GPU runtime NOW...", flush=True)
            time.sleep(2.0)
        except Exception:
            traceback.print_exc()
            try:
                drive.flush_and_unmount()
            except Exception:
                pass
            time.sleep(2.0)
            raise
        finally:
            meter.stop.set()
            if AUTO_UNASSIGN:
                runtime.unassign()
    ''')

    part3 = "+ " + repr(s_train_b + "\n") + ", encoding='utf-8')\n\n" + runner_tail

    full_cell = part1 + part2 + part3
    ast.parse(full_cell)

    # Dry-run the file extraction + write_text + AST/import validation in a local temp folder!
    with tempfile.TemporaryDirectory() as tmp:
        troot = Path(tmp)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(m.group(1)))) as zf:
            zf.extractall(troot)
        (troot / "training").mkdir(exist_ok=True)
        ns = {"Path": Path, "root": troot}
        exec("(root / 'physics' / 'spontaneous_micro.py').write_text(" + repr(s_micro + "\n") + ", encoding='utf-8')", ns)
        exec(part2 + part3.split("\n\nfrom cloud import guard")[0], ns)
        ast.parse((troot / "physics" / "spontaneous_micro.py").read_text(encoding="utf-8"))
        ast.parse((troot / "training" / "train_v10_dual_pathway.py").read_text(encoding="utf-8"))

    REFS_DIR.mkdir(parents=True, exist_ok=True)
    (REFS_DIR / "v10_part1.txt").write_text(part1, encoding="utf-8")
    (REFS_DIR / "v10_part2.txt").write_text(part2, encoding="utf-8")
    (REFS_DIR / "v10_part3.txt").write_text(part3, encoding="utf-8")
    (ROOT / "cloud" / "v10_zero_b64_cell.py").write_text(full_cell, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "PASS",
                "part1_chars": len(part1),
                "part2_chars": len(part2),
                "part3_chars": len(part3),
                "total_chars": len(full_cell),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
