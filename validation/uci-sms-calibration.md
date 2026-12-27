# External validation: real SMS classifier confidence

**Executed December 27, 2026 UTC.** This is a real labeled-data/model inference test of selective classification and calibration, **not** a proof of LLM factuality, general hallucination prevention, or future risk guarantees.

## Provenance

- Data: Almeida, T. & Hidalgo, J. (2011), [SMS Spam Collection, UCI](https://doi.org/10.24432/C5CC84), CC BY 4.0. [Dataset page](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). Use source download; no messages or phone numbers are redistributed here. ZIP SHA-256 `1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3` (203,415 bytes).
- AbstentionEval [commit 2ee7fc8](https://github.com/Saldwais/AbstentionEval/commit/2ee7fc85fa3d338efb977593b0412510ecde396f). All three local CLI/package source blobs matched the pinned GitHub files.
- CPU only; Python 3.12.16, scikit-learn 1.8.0, NumPy 2.3.5, SciPy 1.17.0, joblib 1.5.3, threadpoolctl 3.6.0.
- 5,574 raw rows; normalized case and whitespace, collapsed exact duplicate texts, excluded any contradictory labels (0 found). 5,159 unique retained, 642 spam. Fixed seeds; stratified training (3,095), tuning (1,032), independent held-out (1,032); vocabulary and classifier fit only on training. Exact normalized duplicates do not cross splits; near duplicates and related senders/templates may still do so. Actual model: TF-IDF unigram/bigram features and logistic regression. Confidence is maximum predicted class probability, not a calibrated probability by assumption. Correctness is against the independent dataset label.

## Observed CLI results

Target observed tuning risk 1%, minimum coverage 40%. The selected confidence threshold was `0.8534006426542905`; it was applied unchanged to the held-out set.

| Metric | Tuning | Held-out |
|---|---:|---:|
| Count | 1,032 | 1,032 |
| Full-coverage accuracy | 97.6744% | 98.0620% |
| Mean confidence | 94.1978% | 93.8466% |
| Brier score | 0.022045 | 0.017380 |
| Equal-width 10-bin ECE | 0.034766 | 0.043186 |
| Tie-grouped AURC | 0.003185 | 0.001376 |
| Answered at threshold | 941 | 931 |
| Abstained | 91 | 101 |
| Coverage | 91.1822% | 90.2132% |
| Incorrect among answered | 9 | 3 |
| Selective error | 0.9564% | 0.3222% |
| Selective accuracy | 99.0436% | 99.6778% |
| Nominal Wilson 95% interval for selective error | [0.5040%, 1.8077%] | [0.1096%, 0.9431%] |

Both CLI invocations returned exit 0. Independent NumPy calculations of full coverage accuracy and Brier matched the CLI values (floating-point tolerance). The policy refused roughly 10% of held-out messages; the observed lower risk comes at that coverage cost. Historical UCI text does not prove current spam protection or new-data generalization; the 1% tuning target is exploratory. This is a single stratified split, not a preregistered multi-dataset benchmark, and its threshold is not a deployment recommendation.

## Reproduction

In a fresh Linux directory, clone pinned tool source and obtain the free model training dependencies (no AI API key or paid GPU). The script below creates transient CSVs in Linux memory-only file descriptors, runs the actual documented Python module CLI, and prints aggregate metrics without showing message text. Run it from the parent of `AbstentionEval/`, not inside the repository. Numerical results can vary slightly by BLAS/platform.

```sh
git clone https://github.com/Saldwais/AbstentionEval.git
git -C AbstentionEval checkout 2ee7fc85fa3d338efb977593b0412510ecde396f
python -m pip install scikit-learn==1.8.0 numpy==2.3.5 scipy==1.17.0 joblib==1.5.3 threadpoolctl==3.6.0
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce_sms.py
```

Save this as `reproduce_sms.py` in the surrounding directory:

```python
import urllib.request,zipfile,io,hashlib,collections,os,csv,subprocess,sys,json
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
data=urllib.request.urlopen('https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip',timeout=30).read()
print('archive_sha256',hashlib.sha256(data).hexdigest())
raw=zipfile.ZipFile(io.BytesIO(data)).read('SMSSpamCollection').decode('utf-8')
by=collections.defaultdict(set)
for line in raw.splitlines():
    if not line: continue
    lab,msg=line.split('\t',1); assert lab in ('ham','spam')
    by[' '.join(msg.casefold().split())].add(lab)
msgs=[m for m,v in sorted(by.items()) if len(v)==1]
y=np.array([int(by[m]=={'spam'}) for m in msgs])
train,other=train_test_split(np.arange(len(msgs)),test_size=.4,random_state=17,stratify=y)
val,test=train_test_split(other,test_size=.5,random_state=18,stratify=y[other])
assert not (set(train)&set(val)|set(train)&set(test)|set(val)&set(test))
model=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2),LogisticRegression(C=3,solver='liblinear',random_state=17,max_iter=1000))
model.fit([msgs[i] for i in train],y[train])
print('raw lines',len(raw.splitlines()),'unique',len(by),'conflicted',sum(len(v)>1 for v in by.values()),'included',len(msgs),'spam',int(y.sum()),'train',len(train),'tune',len(val),'test',len(test))
def evalset(indices,cmd):
    prob=model.predict_proba([msgs[i] for i in indices]); pred=model.classes_[np.argmax(prob,axis=1)]; confidence=np.max(prob,axis=1); correct=(pred==y[indices])
    out=io.StringIO();w=csv.writer(out);w.writerow(['id','confidence','correct']);w.writerows((int(i),repr(float(c)),int(k)) for i,c,k in zip(indices,confidence,correct))
    fd=os.memfd_create('eval');os.write(fd,out.getvalue().encode());os.lseek(fd,0,0)
    try:
       res=subprocess.run([sys.executable,'-m','abstention_eval','/proc/self/fd/'+str(fd),*cmd],cwd='AbstentionEval',pass_fds=[fd],capture_output=True,text=True,check=True)
    finally:os.close(fd)
    doc=json.loads(res.stdout); print('metrics',{k:doc[k] for k in ('sample_size','accuracy','mean_confidence','brier','ece','aurc_tie_grouped')}); print('data count',len(indices),'independent accuracy',sum(correct)/len(indices),'independent brier',float(np.mean((confidence-correct)**2)))
    return doc
v=evalset(val,['--target-risk','0.01','--min-coverage','0.4']); print('TUNE',v['policy'])
threshold=v['policy']['point']['threshold']; t=evalset(test,['--threshold',str(threshold)]); print('TEST',t['policy'])
```
