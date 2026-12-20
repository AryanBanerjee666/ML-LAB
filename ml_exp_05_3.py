
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, auc

X, y = make_classification(n_samples=20,n_features=5,n_informative=3,n_redundant=0,random_state=42)
print("Feature Matrix X:")
print(pd.DataFrame(X))

print("\nTarget Vector y:")
print(y)
X_train, X_test, y_train, y_test = train_test_split(X, y,test_size=0.5,random_state=42,stratify=y)

model = LogisticRegression()
model.fit(X_train, y_train)

y_probs = model.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)

auc_score = auc(fpr, tpr)

print("\nAUC Score:", round(auc_score, 4))

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr,color='blue',linewidth=2,label=f'Logistic Regression (AUC = {auc_score:.4f})')
plt.plot([0, 1], [0, 1], color='red', linestyle='--',label='Random Classifier' )

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver Operating Characteristic (ROC) Curve")

plt.legend()
plt.grid(True)
plt.show()
