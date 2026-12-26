"""Run from repository root with python tools/build_figures.py."""
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "modules"))
import eem_core
import fticr_core

data = root / "demo_data"
p = fticr_core.parse_uploaded_file((data / "fticr_ms/sample_A_full.csv").read_bytes())
a = fticr_core.fast_formula_assigner(p.nlargest(300, "intensity"), ppm_tolerance=2)
d = fticr_core.calculate_descriptors(a, lang="en")
km, kmd, nominal = fticr_core.compute_kmd(p.mass.values, base_key="CH2")
samples = [eem_core.load_eem_file(f.read_bytes(), sample_id=f.stem)
           for f in sorted((data / "eem").glob("*.csv"))]
tensor, em, ex, valid = eem_core.build_eem_tensor(samples)
profiles = eem_core.fit_parafac(tensor, n_components=2, random_state=42, n_starts=1)["em_profiles"]
assert profiles.shape == (len(em), 2)
frame = pd.read_csv(data / "multimodal_ml/chemo_unified_multimodal.csv")
features = StandardScaler().fit_transform(frame.drop(columns=["Sample_ID", "Class_Target"]).dropna(axis=1))
pca = PCA(n_components=3, svd_solver="full").fit(features)
pls = PLSRegression(n_components=3, scale=False).fit(features, frame.Class_Target)
s = samples[0]
assert s.data.shape == (len(s.em), len(s.ex))
out = dict(mass=p.mass, intensity=100*p.intensity/p.intensity.max(),
           nominal=nominal, kmd=kmd, oc=d["O/C"], hc=d["H/C"], formula=d.Formula,
           error=d.error_ppm, ex=s.ex, em=s.em, z=s.data, wavelengths=em,
           surface=eem_core.remove_scatter_bands(s.data.copy(), s.ex, s.em),
           profiles=(profiles / profiles.max(axis=0)).T, ids=frame.Sample_ID,
           groups=frame.Class_Target, pca=pca.transform(features).T,
           variance=100*pca.explained_variance_ratio_, pls=pls.x_scores_.T)


def convert(v):
    arr = np.asarray(v)
    return (arr.round(7) if arr.dtype.kind == "f" else arr).tolist()


(root / "docs/figures.json").write_text(json.dumps(out, default=convert, allow_nan=False,
                                                  separators=(",", ":")), encoding="utf-8")
print(len(p), len(d), s.data.shape, s.em[[0,-1]], s.ex[[0,-1]], out["variance"])
