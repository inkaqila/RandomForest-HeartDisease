import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score
import joblib, os

os.makedirs("static", exist_ok=True)

# --- Load Dataset ---
df = pd.read_csv("heart.csv")

# --- Pisahkan fitur & target ---
X = df.drop("target", axis=1)
y = df["target"]

# --- Split Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Train Model ---
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# --- Simpan Model ---
joblib.dump(model, "model_rf.pkl")
print("✅ Model tersimpan ke model_rf.pkl")

# --- Evaluasi ---
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n🎯 Hasil Evaluasi Model")
print("Akurasi :", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# --- Confusion Matrix ---
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="RdPu")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("static/confusion_matrix.png")
plt.close()

# --- ROC Curve ---
fpr, tpr, _ = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, color='purple', lw=2, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0,1], [0,1], 'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("static/roc_curve.png")
plt.close()

# --- Distribusi Target (Countplot) ---
plt.figure(figsize=(6,4))
sns.countplot(x='target', data=df, palette='mako')
plt.title("Distribusi Target Penyakit Jantung")
plt.xlabel("Status (0: Tidak, 1: Ya)")
plt.ylabel("Jumlah")
plt.tight_layout()
plt.savefig("static/target_distribution.png")
plt.close()

# --- Correlation Heatmap ---
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), cmap='rocket', annot=False)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("static/correlation_heatmap.png")
plt.close()

# --- Feature Importance ---
importances = model.feature_importances_
feat_df = pd.DataFrame({"Feature": X.columns, "Importance": importances}).sort_values(by="Importance", ascending=False)
plt.figure(figsize=(8,6))
sns.barplot(x="Importance", y="Feature", data=feat_df, palette="magma")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("static/feature_importance.png")
plt.close()

print("✅ Semua visualisasi tersimpan di folder static/")
print(f"ROC AUC: {roc_auc:.3f}")
