# Real rice-grain classification: confidence selectivity under frozen holdout

AbstentionEval's purpose here is not to train a model, but to independently report when a confidence threshold fails to carry over from tuning to unseen labeled examples. The predeclared policy is a nominal 95% Wilson upper risk bound <=5% with >=60% coverage; threshold chosen only on tuning, then locked before held-out scoring. These are descriptive constraints, not a prospective risk guarantee.

## Measured results

| Model | Held-out full accuracy | Tuning threshold | Tuning answers/errors | Tuning Wilson upper | Held-out answers/errors | Held-out coverage | Held-out observed risk | Held-out Wilson upper | Holdout constraint |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Logistic | 94.09% | 0.6841842956 | 688/23 | 4.97% | 698/25 | 91.60% | 3.58% | 5.23% | FAIL |
| Forest | 93.31% | 0.7698571880 | 649/21 | 4.90% | 671/22 | 88.06% | 3.28% | 4.91% | PASS |

Both tune flags were true; holdout flags logistic false and forest true. Logistic left 64 examples for review; forest left 91. Logistic had better full accuracy and Brier (0.04793 vs 0.05142), lower tie-grouped AURC (0.00995 vs 0.01221); forest ECE was smaller (0.01109 vs 0.01873). This comparison identifies an actual tradeoff between coverage, accuracy and uncertainty. Do not reselect the threshold after seeing failures. A sample-level descriptive pass is not proof of performance for new varieties, imaging devices, batches, or farms. This is agricultural tabular classification, not an LLM or hallucination benchmark.

Raw CLI JSON hashes (SHA-256):
- logistic.json `03482e48cb279c33fccdc5cb225f3d7c2292942a8f8930abbf6c9ee748ed8f61`.
- forest.json `72e90d2943dd56fb82b0d8c2b7df8d4852123a7bf53b37b51bc81f68a8526a8f`.

Companion tool results: [TraceLens rice-grain study](https://github.com/Saldwais/TraceLens/blob/main/validation/rice-grain-case-study.md).

## Provenance and predeclared protocol (2026-12-27 UTC)

External real-data project: [UCI Rice (Cammeo and Osmancik)](https://archive.ics.uci.edu/dataset/545/rice-cammeo-and-osmancik), DOI [10.24432/C5MW4Z](https://doi.org/10.24432/C5MW4Z), CC BY 4.0. Credit: Ilkay Cinar and Murat Koklu, *Classification of Rice Varieties Using Artificial Intelligence Methods* (2019), DOI [10.18201/ijisae.2019355381](https://doi.org/10.18201/ijisae.2019355381). The seven numerical shape measurements were derived from actual images of 3,810 rice grains of two varieties. No raw data or images are redistributed here, no personal data is involved.

- Archive `rice+cammeo+and+osmancik.zip` SHA-256: `fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9`. Input `Rice_Cammeo_Osmancik.arff`.
- Python 3.12.16, numpy 2.3.5, scipy 1.17.0, scikit-learn 1.8.0, CPU only, no paid APIs.
- Predeclared stratified row split: 2,286 train, 762 threshold tuning, 762 held-out test. Seeds 20261227 and 20261228. All three splits disjoint and no exact duplicate feature vectors. Biological batches/farms are not available for group splitting; independence beyond disjoint exact rows is unverified.
- Actual fitted models: standard-scaled logistic regression and random forest (100 trees, max depth 8). Use max class probability as estimated correctness confidence, not a separately calibrated score; correctness is evaluated against the original class label.
- For each single-input perturbation, replace exactly one of seven measurements by its training median, measure change in true-label probability (unperturbed minus perturbed), and pair on held-out grain and input feature. All perturbations are artificial, while the starting grains and labels are actual. Some perturbed feature combinations may be physically implausible.
- AbstentionEval `bd54ff6244ec1fcb7ea6bf407009d8f9b99f92a7` (64/64 unit tests rerun); TraceLens `e9af65fa2b986a0aac93d457300d34f455a2461d` (39/39 rerun). Both public Basic versions downloaded from commit-specific GitHub tarballs.

## Reproduction

In an empty working directory, use Python with the pinned dependencies above. Download the original data and immutable tool revisions:

```sh
curl -fL 'https://archive.ics.uci.edu/static/public/545/rice+cammeo+and+osmancik.zip' -o rice.zip
for spec in 'AbstentionEval bd54ff6244ec1fcb7ea6bf407009d8f9b99f92a7' 'TraceLens e9af65fa2b986a0aac93d457300d34f455a2461d'; do
  set -- $spec
  mkdir "$1"
  curl -fL "https://codeload.github.com/Saldwais/$1/tar.gz/$2" -o "$1.tar.gz"
  tar xzf "$1.tar.gz" -C "$1" --strip-components=1
done
```

Save the following exactly as `reproduce.py`. Actual script SHA256 `f199dec5a86e4125021055ad820b214d5bfff70d6ca6184651b4e93770f29580`.

```python
"""Protocol frozen before training and output inspection.
60/20/20 stratified random split, seed 20261227; no tuning on holdout.
Compare scaled logistic regression and 100-tree forest(max_depth=8).
Policy risk <=5%, coverage >=60% using conservative Wilson tuning.
TraceLens flags: mean shift >.10, spread >.20, sign-epsilon .001.
700 bootstrap replicates, seed 42. Each heldout grain is one paired trial;
single-feature median replacement using training fold medians.
"""
import csv, json, zipfile, io, hashlib
from pathlib import Path
import numpy as np
from scipy.io.arff import loadarff
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn import __version__ as sklearn_version
p=Path(__file__).resolve().parent
raw=(p/"rice.zip").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="fe94e42046b829de21b92b0ffb6a22774fde021328cae799faa802a14e8dbed9"
with zipfile.ZipFile(io.BytesIO(raw)) as z:
    data,meta=loadarff(io.StringIO(z.read("Rice_Cammeo_Osmancik.arff").decode()))
features=list(data.dtype.names[:-1])
X=np.column_stack([data[f] for f in features])
y=np.array([v.decode() for v in data["Class"]])
assert X.shape==(3810,7)
assert np.isfinite(X).all()
assert len(np.unique(X,axis=0))==len(X) # no exact duplicate feature rows
train,rest=train_test_split(np.arange(len(X)),test_size=.4,random_state=20261227,stratify=y)
tune,test=train_test_split(rest,test_size=.5,random_state=20261228,stratify=y[rest])
assert not (set(train)&set(tune) or set(train)&set(test) or set(tune)&set(test))
print("sizes",len(train),len(tune),len(test), "versions",sklearn_version,np.__version__)
models={"logistic":make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=20261227)),
        "forest":RandomForestClassifier(n_estimators=100,max_depth=8,random_state=20261227,n_jobs=1)}
med=np.median(X[train],axis=0)
for name,m in models.items():
    m.fit(X[train],y[train])
    for split,idx in [("tune",tune),("test",test)]:
        probs=m.predict_proba(X[idx])
        pred=m.classes_[probs.argmax(1)]
        with (p/f"{name}-{split}.csv").open("w",newline="") as fp:
            w=csv.writer(fp); w.writerow(["id","confidence","correct"])
            w.writerows((f"grain-{i}",float(c),int(pr==y[i])) for i,c,pr in zip(idx,probs.max(1),pred))
    target=np.searchsorted(m.classes_,y[test])
    orig=m.predict_proba(X[test])[np.arange(len(test)),target]
    with (p/f"{name}-trace.csv").open("w",newline="") as fp:
        w=csv.writer(fp);w.writerow(["layer","feature","trial","value"])
        for j,feat in enumerate(features):
            altered=X[test].copy();altered[:,j]=med[j]
            prob=m.predict_proba(altered)[np.arange(len(test)),target]
            w.writerows(("input",feat,f"grain-{i}",float(delta)) for i,delta in zip(test,orig-prob))
```

Run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce.py
for m in logistic forest; do
  PYTHONPATH="$PWD/AbstentionEval" python -m abstention_eval "$m-tune.csv" --heldout "$m-test.csv" --target-risk .05 --min-coverage .6 --conservative --output "$m.json"
done
PYTHONPATH="$PWD/TraceLens" python -m tracelens logistic-trace.csv forest-trace.csv --delta-threshold .1 --spread-threshold .2 --sign-epsilon .001 --bootstrap-samples 700 --bootstrap-seed 42 --confidence .95 --output traces.json --fail-on-change
```

TraceLens last command is expected to exit 1 (review required, valid report). Run from a fresh directory because report output refuses overwrite. Floating-point details may vary between platforms.
