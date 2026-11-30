
#!/usr/bin/env python3

"""
n1 = avg #CFs violating ontology range/disjointness WITHOUT the loss
n2 = avg #CFs violating them WITH the range+disjoint loss(each averaged over --runs repetitions, DiCE-genetic is random)
ideal n2 == 0, required n2 < n1,
leak = violations in n2 on features whose range IS in the loss (must be 0).

Run:
    pip install pandas numpy scikit-learn dice-ml rdflib matplotlib
    python german_credit_ontology.py --ontology credit.ttl --runs 2 --num_applicants 3   # smoke test
    python german_credit_ontology.py --ontology credit.ttl --runs 15 --num_applicants 30 # real run
"""
import os, json, argparse, random, warnings
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from rdflib import Graph
from rdflib.collection import Collection
from rdflib.namespace import RDF, RDFS, OWL, XSD
import dice_ml
from dice_ml.explainer_interfaces.dice_genetic import DiceGenetic

warnings.filterwarnings("ignore")
OUT_DIR = os.path.join("results", "constraint_experiment")


# Dataset definition (OpenML credit-g)
CONT = ["duration", "credit_amount", "installment_rate", "residence_since",
        "age", "existing_credits", "num_dependents"]
CAT = ["checking_status", "credit_history", "purpose", "savings_status", "employment",
       "personal_status", "other_debtors", "property_magnitude", "other_payment_plans",
       "housing", "job", "own_telephone", "foreign_worker"]
ALL_FEATS = CONT + CAT
DEFAULT_IMMUTABLE = ["age", "personal_status", "foreign_worker", "num_dependents"]

# label -> ordinal rank (exact lower-case match), must agree with the ontology ranges
# (checking 1..3, employment 1..5).  Labels not listed (e.g. "no checking") get no ordinal.
ORDINALS = {
    "checking_status": {"<0": 1, "0<=x<200": 2, ">=200": 3},
    "savings_status": {"<100": 1, "100<=x<500": 2, "500<=x<1000": 3, ">=1000": 4},
    "employment": {"unemployed": 1, "<1": 2, "1<=x<4": 3, "4<=x<7": 4, ">=7": 5},
}

# ontology data-property -> feature 
PROP_TO_KEY = {
    "hasAge": "age", "hasCreditAmount": "credit_amount", "hasDurationMonths": "duration",
    "hasInstallmentRate": "installment_rate", "hasNumDependents": "num_dependents",
    "hasNumExistingCredits": "existing_credits", "hasPresentResidence": "residence_since",
    "hasCheckingOrdinal": "checking_status_ordinal",
    "hasSavingsOrdinal": "savings_status_ordinal",
    "hasEmploymentOrdinal": "employment_ordinal",
}

def _lab(cf, f): return str(cf.get(f, "")).strip().lower()
# owl:disjointWith rules 
CLASS_RULES = {
    "Adult": lambda cf: float(cf["age"]) >= 18,
    "Minor": lambda cf: float(cf["age"]) < 18,
    "NoChecking": lambda cf: "no checking" in _lab(cf, "checking_status"),
    "OverdrawnChecking": lambda cf: _lab(cf, "checking_status") == "<0",
    "LowChecking": lambda cf: _lab(cf, "checking_status").startswith("0<="),
    "HealthyChecking": lambda cf: _lab(cf, "checking_status") == ">=200",
    "Unemployed": lambda cf: _lab(cf, "employment") == "unemployed",
    "EmploymentUnder1": lambda cf: _lab(cf, "employment") == "<1",
    "Employment1to4": lambda cf: _lab(cf, "employment").startswith("1<="),
    "Employment4to7": lambda cf: _lab(cf, "employment").startswith("4<="),
    "Employment7Plus": lambda cf: _lab(cf, "employment") == ">=7",
    "SmallSavings": lambda cf: _lab(cf, "savings_status") == "<100",
    "ModestSavings": lambda cf: _lab(cf, "savings_status").startswith("100<="),
    "MediumSavings": lambda cf: _lab(cf, "savings_status").startswith("500<="),
    "LargeSavings": lambda cf: _lab(cf, "savings_status") == ">=1000",
    "UnknownSavings": lambda cf: "no known" in _lab(cf, "savings_status"),
    "HomeOwner": lambda cf: _lab(cf, "housing") == "own",
    "Renter": lambda cf: _lab(cf, "housing") == "rent",
    "RentFreeResident": lambda cf: _lab(cf, "housing") == "for free",
}

def local(u): return str(u).rstrip("/").split("/")[-1].split("#")[-1]


# Data + model

class DummyEncoder:
    """One-hot encode categoricals, keep continuous as is."""
    def __init__(self, categorical_cols):
        self.cat = categorical_cols; self.dummy_cols = None
    def fit(self, X):
        self.dummy_cols = pd.get_dummies(X[self.cat].astype(str), dtype=float).columns.tolist(); return self
    def transform(self, X):
        d = pd.get_dummies(X[self.cat].astype(str), dtype=float).reindex(columns=self.dummy_cols, fill_value=0.0)
        c = X[[c for c in X.columns if c not in self.cat]].reset_index(drop=True).astype(float)
        return pd.concat([c, d.reset_index(drop=True)], axis=1).values.astype(float)
    def fit_transform(self, X): return self.fit(X).transform(X)


class EncodedModel:
    def __init__(self, model, preproc, feats):
        self.model, self.preproc, self.feats = model, preproc, feats
    def _df(self, X):
        return X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=self.feats)
    def predict(self, X): return self.model.predict(self.preproc.transform(self._df(X)))
    def predict_proba(self, X): return self.model.predict_proba(self.preproc.transform(self._df(X)))


def load_german():
    df = fetch_openml(name="credit-g", version=1, as_frame=True).frame.copy()
    df = df.rename(columns={"installment_commitment": "installment_rate",
                            "other_parties": "other_debtors"})
    X = df[ALL_FEATS].copy()
    for c in CAT: X[c] = X[c].astype(str)
    for c in CONT: X[c] = X[c].astype(float)
    y = (df["class"].astype(str) == "good").astype(int)       # good=1, bad=0
    return X, y



# Ontology constraint checker

class ConstraintChecker:
    def __init__(self, ttl_path):
        g = Graph(); g.parse(ttl_path, format="turtle")
        self.bounds = self._ranges(g)
        self.groups = self._disjoint(g)
        print("Range constraints read from ontology:")
        for k, b in self.bounds.items():
            print(f"   {k:26s} lower_bound={b['lower_bound']} (incl={b['lo_incl']})  upper_bound={b['upper_bound']} (incl={b['hi_incl']})")
        print(f"Disjoint groups read from ontology: {len(self.groups)}")

    @staticmethod
    def _ranges(g):
        out = {}
        for prop in g.subjects(RDF.type, OWL.DatatypeProperty):
            key = PROP_TO_KEY.get(local(prop))
            if key is None: continue
            b = dict(lower_bound=None, upper_bound=None, lo_incl=True, hi_incl=True)
            for rng in g.objects(prop, RDFS.range):
                base = g.value(rng, OWL.onDatatype)
                lst = g.value(rng, OWL.withRestrictions)
                if lst is None: continue
                for item in Collection(g, lst):
                    for p, v in g.predicate_objects(item):
                        v = float(v)
                        if p == XSD.minInclusive: b.update(lower_bound=v, lo_incl=True)
                        elif p == XSD.minExclusive: b.update(lower_bound=v, lo_incl=False)
                        elif p == XSD.maxInclusive: b.update(upper_bound=v, hi_incl=True)
                        elif p == XSD.maxExclusive: b.update(upper_bound=v, hi_incl=False)
            if b["lower_bound"] is not None or b["upper_bound"] is not None:
                out[key] = b
        return out

    @staticmethod
    def _disjoint(g):
        groups = []
        for node in g.subjects(RDF.type, OWL.AllDisjointClasses):
            groups.append([local(c) for c in Collection(g, g.value(node, OWL.members))])
        for a, b in g.subject_objects(OWL.disjointWith):
            groups.append([local(a), local(b)])
        return groups

    @staticmethod
    def value(cf, key):
        if key.endswith("_ordinal"):
            base = key[:-len("_ordinal")]
            return ORDINALS.get(base, {}).get(str(cf.get(base, "")).strip().lower())
        return cf.get(key)

    def range_violations(self, cf):
        v = []
        for key, b in self.bounds.items():
            try: x = float(self.value(cf, key))
            except (TypeError, ValueError): continue
            if np.isnan(x): continue
            if b["lower_bound"] is not None and (x < b["lower_bound"] or (x == b["lower_bound"] and not b["lo_incl"])):
                v.append((key, "range", (b["lower_bound"] - x) + (0 if b["lo_incl"] else 1e-3)))
            if b["upper_bound"] is not None and (x > b["upper_bound"] or (x == b["upper_bound"] and not b["hi_incl"])):
                v.append((key, "range", (x - b["upper_bound"]) + (0 if b["hi_incl"] else 1e-3)))
        return v

    def disjoint_violations(self, cf):
        v = []
        for grp in self.groups:
            inside = []
            for c in grp:
                rule = CLASS_RULES.get(c)
                if rule is None: continue
                try:
                    if rule(cf): inside.append(c)
                except Exception: pass
            if len(inside) >= 2: v.append(("|".join(grp), inside))
        return v

    def penalty(self, cf, scales):
        rl = sum(a / scales.get(k, 1.0) for k, _, a in self.range_violations(cf))
        return rl, float(len(self.disjoint_violations(cf)))

# DiCE-genetic + range/disjoint loss

class ConstraintAwareDiceGenetic(DiceGenetic):
    checker = None; scales = {}; base_row = None
    lam_range = 10.0; lam_disj = 10.0
    _warned = False

    def _decode(self, cfs):
        arr = np.array(cfs, dtype=object)
        try: return self.label_decode(arr)
        except Exception: return pd.DataFrame(arr, columns=self.data_interface.feature_names)

    def compute_loss(self, cfs, desired_range, desired_class):
        loss = super().compute_loss(cfs, desired_range, desired_class)
        if self.checker is None: return loss
        try:
            df = self._decode(cfs)
            pen = np.zeros(len(df))
            for i in range(len(df)):
                row = self.base_row.copy()
                for c in df.columns: row[c] = df.iloc[i][c]
                rl, dl = self.checker.penalty(row, self.scales)
                pen[i] = self.lam_range * rl + self.lam_disj * dl
            loss = np.array(loss, dtype=float)
            loss[:, 1] += pen
        except Exception as e:
            if not ConstraintAwareDiceGenetic._warned:
                print(f"[warn] constraint loss NOT applied: {e}")
                ConstraintAwareDiceGenetic._warned = True
        return loss


def generate(orig, use_loss, data, model, loss_checker, scales, immut, permitted, n_cfs, lam_r, lam_d):
    if use_loss:
        exp = ConstraintAwareDiceGenetic(data, model)
        exp.checker, exp.scales, exp.base_row = loss_checker, scales, orig
        exp.lam_range, exp.lam_disj = lam_r, lam_d
    else:
        exp = DiceGenetic(data, model)
    q = pd.DataFrame([orig])
    for c in CONT: q[c] = q[c].astype(float)
    res = exp.generate_counterfactuals(
        q, total_CFs=n_cfs, desired_class="opposite",
        features_to_vary=[f for f in ALL_FEATS if f not in immut],
        permitted_range=permitted, diversity_weight=2.0,
        posthoc_sparsity_algorithm="binary", posthoc_sparsity_param=0.2)
    df = res.cf_examples_list[0].final_cfs_df
    out = []
    if df is not None and len(df) > 0:
        for _, row in df.iterrows():
            full = orig.copy()
            for c in row.index:
                if c in full.index: full[c] = row[c]
            out.append(full)
    return out


# CFs actionability

def _changed(a, b):
    try: return abs(float(a) - float(b)) > 1e-9
    except (TypeError, ValueError): return str(a) != str(b)

def is_actionable(orig, cf, immut):
    mutable = any(_changed(orig[f], cf[f]) for f in ALL_FEATS if f not in immut)
    frozen = any(_changed(orig[f], cf[f]) for f in immut)
    return mutable and not frozen



# One run of one arm

def run_arm(arm, use_loss, seed, selected, X_test, data, model, eval_ck, loss_ck, scales,
            covered, immut, permitted, n_cfs, lam_r, lam_d):
    np.random.seed(seed); random.seed(seed)
    rec = dict(arm=arm, seed=seed, n_cfs=0, n_violating=0, n_range=0,
               n_disjoint=0, n_leak=0, n_uncovered=0, n_actionable=0)
    per = {}
    for idx in selected:
        orig = X_test.iloc[idx]
        try:
            cfs = generate(orig, use_loss, data, model, loss_ck, scales, immut, permitted, n_cfs, lam_r, lam_d)
        except Exception as e:
            print(f"   [skip applicant {idx}] {e}"); continue
        for cf in cfs:
            rec["n_cfs"] += 1
            rv, dv = eval_ck.range_violations(cf), eval_ck.disjoint_violations(cf)
            rec["n_actionable"] += int(is_actionable(orig, cf, immut))
            if rv or dv: rec["n_violating"] += 1
            for key, kind, _ in rv:
                rec["n_range"] += 1
                per[(key, kind)] = per.get((key, kind), 0) + 1
                rec["n_leak" if key in covered else "n_uncovered"] += 1
            for gname, _ in dv:
                rec["n_disjoint"] += 1
                per[(gname, "disjoint")] = per.get((gname, "disjoint"), 0) + 1
    return rec, per



# Report + plots

def report(runs, feats):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n1 = runs[runs.arm == "n1_no_loss"]; n2 = runs[runs.arm == "n2_with_loss"]
    print("\n" + "=" * 74 + "\nRESULTS (mean +- std over runs)\n" + "=" * 74)
    for c, lab in [("n_cfs", "CFs generated"), ("n_violating", "CFs violating range/disjoint"),
                   ("n_range", "  range violations"),
                   ("n_disjoint", "  disjointness violations"),
                   ("n_leak", "  violations on features IN the loss"),
                   ("n_uncovered", "  violations on features NOT in the loss"),
                   ("n_actionable", "actionable CFs ")]:
        print(f"{lab:46s} n1={n1[c].mean():8.2f}+-{n1[c].std():5.2f}   n2={n2[c].mean():8.2f}+-{n2[c].std():5.2f}")
    N1, N2, leak = n1.n_violating.mean(), n2.n_violating.mean(), n2.n_leak.mean()
    print("-" * 74)
    print(f"n1 = {N1:.2f}   n2 = {N2:.2f}   reduction = {100*(1-N2/N1) if N1 else float('nan'):.1f}%")
    print(f"Ideal  (n2 == 0)             : {'YES' if N2 == 0 else 'no'}")
    print(f"Needed (n2 < n1)             : {'PASS' if N2 < N1 else 'FAIL'}")
    print(f"Leak   (n2 on loss feats = 0): {'PASS' if leak == 0 else f'FAIL ({leak:.2f}/run: loss ineffective for those features)'}")
    print(f"CFs actionable share       : n1={n1.n_actionable.sum()/max(n1.n_cfs.sum(),1):.1%}  n2={n2.n_actionable.sum()/max(n2.n_cfs.sum(),1):.1%}")

    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    ax[0].plot(n1.run, n1.n_violating, "o-", label=f"n1 no loss (avg {N1:.1f})")
    ax[0].plot(n2.run, n2.n_violating, "s-", label=f"n2 with loss (avg {N2:.1f})")
    ax[0].set_xlabel("run"); ax[0].set_ylabel("# violating CFs"); ax[0].legend(); ax[0].set_title("Violations per run")
    ax[1].bar(["n1\nno loss", "n2\nwith loss"], [N1, N2], color=["#c0504d", "#4f81bd"],
            )
    ax[1].set_title("Average violations (n1 vs n2)")
    if len(feats):
        pf = feats.groupby(["constraint", "arm"])["number_of_violations"].sum().unstack(fill_value=0) / runs.run.nunique()
        pf = pf.reindex(columns=["n1_no_loss", "n2_with_loss"], fill_value=0)
        pf.plot.barh(ax=ax[2], color=["#c0504d", "#4f81bd"]); ax[2].set_title("Avg violations per run by constraint")
    else:
        ax[2].text(0.5, 0.5, "no violations in either arm", ha="center"); ax[2].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "n1_vs_n2.png"), dpi=150)
    json.dump(dict(n1=N1, n2=N2, ideal=bool(N2 == 0), n2_lt_n1=bool(N2 < N1), loss_feature_leak=float(leak)),
              open(os.path.join(OUT_DIR, "summary.json"), "w"), indent=2)
    print(f"\nSaved to {OUT_DIR}/ : runs.csv, per_constraint.csv, summary.json, n1_vs_n2.png")



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ontology", default="credit.ttl")
    ap.add_argument("--runs", type=int, default=10, help="10-20 repetitions per arm")
    ap.add_argument("--num_applicants", type=int, default=30)
    ap.add_argument("--cfs_per_applicant", type=int, default=15)
    ap.add_argument("--lam_range", type=float, default=10.0)
    ap.add_argument("--lam_disj", type=float, default=10.0)
    ap.add_argument("--widen", type=float, default=0.5,
                    help="DiCE search range = data range widened by this fraction on each side, "
                         "so that range violations CAN happen (0 = DiCE default data range)")
    ap.add_argument("--immutable", nargs="*", default=DEFAULT_IMMUTABLE)
    ap.add_argument("--loss_features", nargs="*", default=None,
                    help="features whose range is in the loss (default: all ontology-bounded)")
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    checker = ConstraintChecker(a.ontology)
    covered = set(a.loss_features) if a.loss_features is not None else set(checker.bounds)
    loss_ck = checker
    if a.loss_features is not None:
        loss_ck = ConstraintChecker.__new__(ConstraintChecker)
        loss_ck.__dict__.update(checker.__dict__)
        loss_ck.bounds = {k: v for k, v in checker.bounds.items() if k in covered}

    print("\nLoading German Credit (OpenML)...")
    X, y = load_german()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    preproc = DummyEncoder(CAT)
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(preproc.fit_transform(X_train), y_train)
    print(f"Model accuracy: {clf.score(preproc.transform(X_test), y_test):.2f}")

    model = dice_ml.Model(model=EncodedModel(clf, preproc, ALL_FEATS), backend="sklearn")
    data = dice_ml.Data(dataframe=pd.concat([X_train, y_train.rename("class")], axis=1),
                        continuous_features=CONT, outcome_name="class")
    scales = {c: float(X_train[c].std() or 1.0) for c in CONT}
    permitted = {}
    if a.widen > 0:
        for c in CONT:
            lo, hi = float(X_train[c].min()), float(X_train[c].max())
            span = hi - lo
            permitted[c] = [lo - a.widen * span, hi + a.widen * span]

    pred = clf.predict(preproc.transform(X_test))
    rejected = np.where(pred == 0)[0]                       # 0 = bad = rejected
    selected = rejected[:min(a.num_applicants, len(rejected))]
    print(f"Applicants: {len(selected)} | runs/arm: {a.runs} | CFs/applicant: {a.cfs_per_applicant}\n")

    rows, frows = [], []
    for r in range(a.runs):
        for arm, use_loss in (("n1_no_loss", False), ("n2_with_loss", True)):
            print(f"run {r+1}/{a.runs}  {arm}")
            rec, per = run_arm(arm, use_loss, 42 + r, selected, X_test, data, model, checker, loss_ck,
                               scales, covered, a.immutable, permitted, a.cfs_per_applicant,
                               a.lam_range, a.lam_disj)
            rec["run"] = r; rows.append(rec)
            for (k, kind), n in per.items():
                frows.append(dict(run=r, arm=arm, constraint=k, Loss=kind, number_of_violations=n, in_loss=(k in covered)))
    runs = pd.DataFrame(rows); feats = pd.DataFrame(frows)
    runs.to_csv(os.path.join(OUT_DIR, "runs.csv"), index=False)
    feats.to_csv(os.path.join(OUT_DIR, "per_constraint.csv"), index=False)
    report(runs, feats)


if __name__ == "__main__":
    main()
