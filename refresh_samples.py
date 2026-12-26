"""Rebuild the offline gallery with all four trained models and both PUCPR maps."""
import json
from classic_app import analyze, samples, methods, Path, cv2


def rebuild():
    counts, original = {}, {}
    out = Path("report/demo")
    out.mkdir(exist_ok=True, parents=True)
    for method, key in methods.items():
        counts[key], original[key] = {}, {}
        for p in samples:
            camera = p.stem.split("_")[0]
            frame, r = analyze(p, camera, method)
            assert cv2.imwrite(str(out / (key + "_" + p.name)), frame)
            counts[key][p.name] = [r["empty"], r["total"]]
            if camera == "pucpr":
                base_frame, base = analyze(p, camera, method, False)
                assert base["total"] == 100 and r["total"] == 302
                assert all(r["slots"][i] == s for i, s in base["slots"].items())
                assert cv2.imwrite(str(out / ("base_" + key + "_" + p.name)), base_frame)
                original[key][p.name] = [base["empty"], base["total"]]
            else:
                original[key][p.name] = counts[key][p.name]
            print(key, p.name, r["empty"], r["total"], flush=True)
    for name, data in [("counts", counts), ("counts_original", original)]:
        Path("report/" + name + ".json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    rebuild()

