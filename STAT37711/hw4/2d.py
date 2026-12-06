import pandas as pd
from tqdm import tqdm
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from joblib import Parallel, delayed


SEED: int = 42


### --- Data Loading ---
def make_data_lalonde(df):
    df_new = df.drop(['nodegree'], axis=1)
    df_new['pos74'] = (df_new['RE74'] > 0).astype(int)
    df_new['pos75'] = (df_new['RE75'] > 0).astype(int)
    df_new['treatment'] = df_new['treatment'].astype(int)
    return df_new

col_names = ['treatment', 'age', 'education', 'black', 'hispanic', 'married', 'nodegree', 'RE74', 'RE75', 'RE78']
control = pd.read_csv('https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/psid_controls.txt', header=None, sep=r"\s\s", names=col_names, engine='python')
treatment = pd.read_csv('https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/nswre74_treated.txt', header=None, sep=r"\s\s", names=col_names, engine='python')

lalonde1 = pd.concat([control, treatment]).reset_index(drop=True)
lalonde1 = make_data_lalonde(lalonde1)

confounders = lalonde1.drop(columns=['RE78', 'treatment'])
outcome     = lalonde1['RE78']
treatment   = lalonde1['treatment']

X_w_treatment = confounders.copy()
X_w_treatment["treatment"] = treatment


# --- ATT Estimator Function ---
def att_estimate(X: pd.DataFrame, y: pd.DataFrame, seed: int = 42) -> float:
    Q = RandomForestRegressor(random_state=seed, max_depth=None, n_estimators=500, verbose=False)
    Q.fit(X, y)

    treatment_mask = X['treatment'] == 1

    X1 = X[treatment_mask].copy()   # Note, we only look at treated individuals
    X1['treatment'] = 1

    X0 = X[treatment_mask].copy()   # Note, we only look at treated individuals
    X0['treatment'] = 0

    Q1 = Q.predict(X1)
    Q0 = Q.predict(X0)

    return np.mean(Q1 - Q0)


# --- Parallelize Bootstrap ---
rng = np.random.default_rng(seed = SEED)
n = X_w_treatment.shape[0]
B: int = 1_000

all_idx = [rng.integers(0, n, n) for _ in range(B)]

att_estimators = Parallel(n_jobs=-1)(
    delayed(att_estimate)(X_w_treatment.iloc[idx], outcome.iloc[idx], SEED)
    for idx in tqdm(all_idx, desc="Generating Bootstrap Replicates")
)

out_dir = Path(__file__).parent / "saved_data"
out_dir.mkdir(exist_ok=True)

pd.DataFrame(data = {'att_estimators' : att_estimators}).to_csv(out_dir / "att_estimators.csv", index=False)