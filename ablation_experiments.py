"""
Ablation Study: Fixed vs Theory-Guided Weighting
=================================================
Compares Fixed vs Theory-Guided weighting across datasets.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import recall_score, f1_score, precision_score
from sklearn.datasets import load_breast_cancer, load_wine, load_digits, load_iris
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


class SpecialistEnsemble:
    """Specialist Ensemble with configurable weighting."""

    def __init__(self, weighting='theory_guided', n_specialists=3, random_state=42):
        self.weighting = weighting
        self.n_specialists = n_specialists
        self.random_state = random_state

    def _create_minority_data(self, X, y):
        rng = np.random.RandomState(self.random_state)
        min_idx = np.where(y == 1)[0]
        maj_idx = np.where(y == 0)[0]
        oversampled = rng.choice(min_idx, size=len(maj_idx), replace=True)
        idx = np.concatenate([oversampled, maj_idx])
        rng.shuffle(idx)
        return X[idx], y[idx]

    def _create_balanced_data(self, X, y):
        rng = np.random.RandomState(self.random_state + 1)
        min_idx = np.where(y == 1)[0]
        maj_idx = np.where(y == 0)[0]
        undersampled = rng.choice(maj_idx, size=len(min_idx), replace=False)
        idx = np.concatenate([min_idx, undersampled])
        rng.shuffle(idx)
        return X[idx], y[idx]

    def _create_majority_data(self, X, y):
        rng = np.random.RandomState(self.random_state + 2)
        idx = rng.choice(len(y), size=len(y), replace=True)
        return X[idx], y[idx]

    def _compute_bias(self, preds, y):
        mask = y == 1
        return preds[mask].mean() - 0.5 if mask.sum() > 0 else 0.0

    def fit(self, X, y):
        self.specialists_ = {'minority': [], 'balanced': [], 'majority': []}

        for i in range(self.n_specialists):
            X_min, y_min = self._create_minority_data(X, y)
            clf = GradientBoostingClassifier(n_estimators=50, random_state=self.random_state + i)
            clf.fit(X_min, y_min)
            self.specialists_['minority'].append(clf)

        for i in range(self.n_specialists):
            X_bal, y_bal = self._create_balanced_data(X, y)
            clf = GradientBoostingClassifier(n_estimators=50, random_state=self.random_state + 10 + i)
            clf.fit(X_bal, y_bal)
            self.specialists_['balanced'].append(clf)

        for i in range(self.n_specialists):
            X_maj, y_maj = self._create_majority_data(X, y)
            clf = GradientBoostingClassifier(n_estimators=50, random_state=self.random_state + 20 + i)
            clf.fit(X_maj, y_maj)
            self.specialists_['majority'].append(clf)

        # Compute biases
        self.biases_ = {}
        for t, clfs in self.specialists_.items():
            preds = np.mean([c.predict_proba(X)[:, 1] for c in clfs], axis=0)
            self.biases_[t] = self._compute_bias(preds, y)

        # Set weights
        if self.weighting == 'fixed':
            self.weights_ = {'minority': 1/3, 'balanced': 1/3, 'majority': 1/3}
        else:
            biases = np.array([self.biases_['minority'], self.biases_['balanced'], self.biases_['majority']])
            shifted = biases - biases.min() + 0.1
            norm = shifted / shifted.sum()
            self.weights_ = {'minority': norm[0], 'balanced': norm[1], 'majority': norm[2]}
        return self

    def predict(self, X):
        type_preds = {}
        for t, clfs in self.specialists_.items():
            type_preds[t] = np.mean([c.predict_proba(X)[:, 1] for c in clfs], axis=0)
        ensemble = sum(self.weights_[t] * type_preds[t] for t in self.weights_)
        return (ensemble > 0.5).astype(int)


def load_datasets():
    """Load datasets."""
    datasets = {}

    # sklearn
    data = load_breast_cancer()
    X, y = data.data, (data.target == 0).astype(int)
    datasets['breast_cancer'] = (X, y)

    data = load_wine()
    y = (data.target == 2).astype(int)
    datasets['wine'] = (data.data, y)

    data = load_iris()
    y = (data.target == 0).astype(int)
    datasets['iris_setosa'] = (data.data, y)

    digits = load_digits()
    for d in [0, 1, 5, 8, 9]:
        y = (digits.target == d).astype(int)
        datasets[f'digits_{d}'] = (digits.data, y)

    # External - GitHub
    urls = {
        'pima': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv',
        'ionosphere': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/ionosphere.csv',
        'sonar': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/sonar.csv',
        'german': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv',
        'heart': 'https://raw.githubusercontent.com/jbrownlee/Datasets/master/heart.csv',
    }

    for name, url in urls.items():
        try:
            df = pd.read_csv(url, header=None)
            X = df.iloc[:, :-1].values.astype(float)
            y = df.iloc[:, -1].values
            if isinstance(y[0], str):
                y = (y == np.unique(y)[0]).astype(int)
            else:
                y = y.astype(int)
            if np.sum(y == 1) > np.sum(y == 0):
                y = 1 - y
            datasets[name] = (X, y)
        except:
            pass

    # UCI datasets
    uci = {
        'spambase': 'https://archive.ics.uci.edu/ml/machine-learning-databases/spambase/spambase.data',
        'banknote': 'https://archive.ics.uci.edu/ml/machine-learning-databases/00267/data_banknote_authentication.txt',
        'transfusion': 'https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data',
    }

    for name, url in uci.items():
        try:
            df = pd.read_csv(url, header=None if name != 'transfusion' else 0)
            X = df.iloc[:, :-1].values.astype(float)
            y = df.iloc[:, -1].values.astype(int)
            if np.sum(y == 1) > np.sum(y == 0):
                y = 1 - y
            datasets[name] = (X, y)
        except:
            pass

    return datasets


def run_experiment(datasets):
    """Run ablation experiment."""
    results = []

    print("="*60)
    print("ABLATION: Fixed vs Theory-Guided Weighting")
    print("="*60)

    for name, (X, y) in datasets.items():
        ir = np.sum(y==0) / max(np.sum(y==1), 1)
        print(f"\n{name} (n={len(y)}, IR={ir:.1f})...", end=" ")

        if np.sum(y == 1) < 10:
            print("SKIP")
            continue

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

        metrics = {w: {'recall': [], 'f1': []} for w in ['fixed', 'theory_guided']}

        for train_idx, test_idx in cv.split(X, y):
            X_tr, X_te = X[train_idx], X[test_idx]
            y_tr, y_te = y[train_idx], y[test_idx]

            for w in ['fixed', 'theory_guided']:
                model = SpecialistEnsemble(weighting=w, random_state=42)
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_te)
                metrics[w]['recall'].append(recall_score(y_te, y_pred, zero_division=0))
                metrics[w]['f1'].append(f1_score(y_te, y_pred, zero_division=0))

        r_fixed = np.mean(metrics['fixed']['recall'])
        r_theory = np.mean(metrics['theory_guided']['recall'])
        f1_fixed = np.mean(metrics['fixed']['f1'])
        f1_theory = np.mean(metrics['theory_guided']['f1'])
        delta = r_theory - r_fixed

        results.append({
            'dataset': name, 'IR': ir,
            'fixed_recall': r_fixed, 'theory_recall': r_theory,
            'fixed_f1': f1_fixed, 'theory_f1': f1_theory,
            'delta_recall': delta,
            'improved': delta > 0,
            'degraded': delta < -0.01
        })

        status = "+" if delta > 0 else ("-" if delta < -0.01 else "=")
        print(f"Recall: {r_fixed:.3f}→{r_theory:.3f} ({delta*100:+.1f}%) [{status}]")

    return pd.DataFrame(results)


def print_summary(df):
    """Print summary."""
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    n_imp = df['improved'].sum()
    n_deg = df['degraded'].sum()

    print(f"\nImproved: {n_imp}/{len(df)}")
    print(f"Degraded: {n_deg}/{len(df)}")
    print(f"\nMean Recall: {df['fixed_recall'].mean():.3f} → {df['theory_recall'].mean():.3f} ({df['delta_recall'].mean()*100:+.1f}%)")
    print(f"Mean F1:     {df['fixed_f1'].mean():.3f} → {df['theory_f1'].mean():.3f}")

    print("\nTop improvements:")
    for _, r in df.nlargest(5, 'delta_recall').iterrows():
        print(f"  {r['dataset']:15s}: {r['delta_recall']*100:+.1f}%")


if __name__ == "__main__":
    datasets = load_datasets()
    print(f"Loaded {len(datasets)} datasets")

    df = run_experiment(datasets)
    print_summary(df)
    df.to_csv('ablation_results.csv', index=False)
    print("\nSaved to ablation_results.csv")
