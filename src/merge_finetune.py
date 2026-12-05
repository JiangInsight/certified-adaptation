import json

import numpy as np

from paths import RESULTS
PROP = RESULTS / "certified_proposals_s4"
FT = RESULTS / "certified_finetune_s4"
MODES = ("full", "lora")


def main():
    added = skipped = 0
    for d in sorted(p for p in FT.iterdir() if p.is_dir() and not p.name.startswith("_")):
        ready = [m for m in MODES if (d / f"complete_{m}.json").exists()]
        if not ready:
            continue
        for f in sorted(d.glob("*.npz")):
            target = PROP / d.name / f.name
            if not target.exists():
                print("no proposal file for", d.name, f.name)
                continue
            z = dict(np.load(target))
            ft = np.load(f)
            new = {}
            for m in ready:
                k = f"ft_{m}"
                v = np.sort(ft[f"test_ft_{m}"].astype(float), axis=-1)
                assert v.shape == z["frozen"].shape and np.isfinite(v).all(), (f, m)
                if k in z:
                    assert np.array_equal(z[k], v), f"{k} differs in {target}"
                    continue
                new[k] = v
            if not new:
                skipped += 1
                continue
            z.update(new)
            tmp = target.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, **z)
            tmp.replace(target)
            meta = target.with_suffix(".json")
            info = json.loads(meta.read_text()) if meta.exists() else {}
            info["finetune"] = sorted(set(info.get("finetune", [])) | set(new))
            meta.write_text(json.dumps(info))
            added += 1
    print("updated", added, "unchanged", skipped)


if __name__ == "__main__":
    main()
