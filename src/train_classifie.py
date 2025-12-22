from build_dataset import build
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

X, y = build("data")

Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_estimators=200)
clf.fit(Xtr, ytr)

yp = clf.predict(Xte)
proba = clf.predict_proba(Xte)[:,1]

print(classification_report(yte, yp))
print("ROC-AUC:", roc_auc_score(yte, proba))
