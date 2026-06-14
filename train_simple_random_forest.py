import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# =============================================================
# FROM-SCRATCH IMPLEMENTATIONS
# =============================================================

# -------------------------------------------------------------
# Decision Tree (used as base learner inside Random Forest)
# -------------------------------------------------------------

class DecisionNode:
    """A node in the decision tree."""
    def __init__(self, feature=None, threshold=None, left=None, right=None, value=None):
        self.feature   = feature    # Feature index to split on
        self.threshold = threshold  # Threshold value for the split
        self.left      = left       # Left subtree  (feature <= threshold)
        self.right     = right      # Right subtree (feature >  threshold)
        self.value     = value      # Leaf value (class label), None for internal nodes

    def is_leaf(self):
        return self.value is not None


class DecisionTree:
    

    def __init__(self, max_depth=10, min_samples_split=2, max_features=None, random_state=None):
        self.max_depth        = max_depth
        self.min_samples_split = min_samples_split
        self.max_features     = max_features   # int or None (use all)
        self.rng              = np.random.RandomState(random_state)
        self.root             = None

    # ---- public API ----

    def fit(self, X, y):
        n_features = X.shape[1]
        self.max_features_ = (
            self.max_features if self.max_features is not None
            else n_features
        )
        self.root = self._grow(X, y, depth=0)
        return self

    def predict(self, X):
        return np.array([self._traverse(x, self.root) for x in X])

    # ---- internal helpers ----

    def _grow(self, X, y, depth):
        n_samples, n_features = X.shape
        n_classes = len(np.unique(y))

        # Stopping conditions → leaf
        if (depth >= self.max_depth or
                n_samples < self.min_samples_split or
                n_classes == 1):
            return DecisionNode(value=self._majority(y))

        # Random feature subset
        feat_indices = self.rng.choice(n_features, self.max_features_, replace=False)

        # Best split among sampled features
        best_feat, best_thresh, best_gain = self._best_split(X, y, feat_indices)

        if best_gain == 0:                      # No informative split
            return DecisionNode(value=self._majority(y))

        # Partition
        left_mask  = X[:, best_feat] <= best_thresh
        right_mask = ~left_mask

        left  = self._grow(X[left_mask],  y[left_mask],  depth + 1)
        right = self._grow(X[right_mask], y[right_mask], depth + 1)

        return DecisionNode(feature=best_feat, threshold=best_thresh,
                            left=left, right=right)

    def _best_split(self, X, y, feat_indices):
        best_gain   = 0.0
        best_feat   = None
        best_thresh = None
        parent_gini = self._gini(y)
        n = len(y)

        for feat in feat_indices:
            thresholds = np.unique(X[:, feat])
            for thresh in thresholds:
                left_mask  = X[:, feat] <= thresh
                right_mask = ~left_mask
                n_l, n_r   = left_mask.sum(), right_mask.sum()
                if n_l == 0 or n_r == 0:
                    continue

                gain = (parent_gini
                        - (n_l / n) * self._gini(y[left_mask])
                        - (n_r / n) * self._gini(y[right_mask]))

                if gain > best_gain:
                    best_gain   = gain
                    best_feat   = feat
                    best_thresh = thresh

        return best_feat, best_thresh, best_gain

    @staticmethod
    def _gini(y):
        n = len(y)
        if n == 0:
            return 0.0
        counts = np.bincount(y)
        probs  = counts / n
        return 1.0 - np.sum(probs ** 2)

    @staticmethod
    def _majority(y):
        return Counter(y).most_common(1)[0][0]

    def _traverse(self, x, node):
        if node.is_leaf():
            return node.value
        if x[node.feature] <= node.threshold:
            return self._traverse(x, node.left)
        return self._traverse(x, node.right)


# -------------------------------------------------------------
# Random Forest
# -------------------------------------------------------------

class RandomForestClassifier:


    def __init__(self, n_estimators=100, max_depth=10,
                 min_samples_split=2, max_features="sqrt",
                 random_state=42, n_jobs=1):
        self.n_estimators     = n_estimators
        self.max_depth        = max_depth
        self.min_samples_split = min_samples_split
        self.max_features     = max_features   
        self.random_state     = random_state
        self.n_jobs           = n_jobs         
        self.trees_           = []
        self.feature_importances_ = None

   

    def fit(self, X, y):
        n_samples, n_features = X.shape
        max_feat = self._resolve_max_features(n_features)

        rng = np.random.RandomState(self.random_state)

        self.trees_ = []
        # Accumulate impurity-decrease importance across trees
        importance_sum = np.zeros(n_features)

        for i in range(self.n_estimators):
            seed = rng.randint(0, 2**31 - 1)

            # Bootstrap sample
            indices = rng.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]

            tree = DecisionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                max_features=max_feat,
                random_state=seed
            )
            tree.fit(X_boot, y_boot)
            self.trees_.append(tree)

   
            importance_sum += self._tree_importance(tree.root, n_features, X_boot, y_boot)

        total = importance_sum.sum()
        self.feature_importances_ = (
            importance_sum / total if total > 0 else importance_sum
        )
        return self

    def predict(self, X):
        all_preds = np.array([tree.predict(X) for tree in self.trees_])
        
        return np.array([Counter(all_preds[:, i]).most_common(1)[0][0]
                         for i in range(X.shape[0])])

    def predict_proba(self, X):
        all_preds = np.array([tree.predict(X) for tree in self.trees_])
        n_samples = X.shape[0]
        classes   = np.unique(all_preds)
        n_classes = len(classes)
        proba     = np.zeros((n_samples, n_classes))
        for i in range(n_samples):
            votes = Counter(all_preds[:, i])
            for cls_idx, cls in enumerate(classes):
                proba[i, cls_idx] = votes.get(cls, 0) / self.n_estimators
        return proba

    # ---- helpers ----

    def _resolve_max_features(self, n_features):
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(n_features)))
        if self.max_features == "log2":
            return max(1, int(np.log2(n_features)))
        if isinstance(self.max_features, int):
            return self.max_features
        return n_features  # None → use all

    def _tree_importance(self, node, n_features, X, y):
        """
        Approximate feature importance via mean decrease in impurity
        by walking every internal node of the tree.
        """
        importance = np.zeros(n_features)
        self._walk_node(node, X, y, importance)
        return importance

    def _walk_node(self, node, X, y, importance):
        if node.is_leaf() or node.feature is None:
            return
        feat = node.feature
        thresh = node.threshold
        left_mask  = X[:, feat] <= thresh
        right_mask = ~left_mask

        n   = len(y)
        n_l = left_mask.sum()
        n_r = right_mask.sum()

        if n > 0 and n_l > 0 and n_r > 0:
            decrease = (DecisionTree._gini(y)
                        - (n_l / n) * DecisionTree._gini(y[left_mask])
                        - (n_r / n) * DecisionTree._gini(y[right_mask]))
            importance[feat] += decrease * n

        self._walk_node(node.left,  X[left_mask],  y[left_mask],  importance)
        self._walk_node(node.right, X[right_mask], y[right_mask], importance)


# =============================================================
# MAIN SCRIPT
# =============================================================

# -------------------------------------------------------------
# 1. Load the dataset
# -------------------------------------------------------------
df = pd.read_csv("skincare_routine_dataset.csv")
print(f"Loaded dataset: {len(df)} samples")

# -------------------------------------------------------------
# 2. Prepare features (X) and target (y)
# -------------------------------------------------------------
skin_map = {"oily": 0, "dry": 1, "combination": 2, "sensitive": 3}
df["skin_type_enc"] = df["skin_type"].map(skin_map).fillna(0)

feature_cols = [
    "age",
    "skin_type_enc",
    "blackheads_conf",
    "dark_spot_conf",
    "nodules_conf",
    "papules_conf",
    "pustules_conf",
    "whiteheads_conf"
]

X = df[feature_cols].values.astype(float)
y = df["target"].values  # 0 = basic, 1 = active

# -------------------------------------------------------------
# 3. Train/Test split
# -------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {len(X_train)}, Test set: {len(X_test)}")

# -------------------------------------------------------------
# 4. Train Random Forest (from scratch)
# -------------------------------------------------------------
print("\nTraining Random Forest (from scratch)...")
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)
model.fit(X_train, y_train)

# -------------------------------------------------------------
# 5. Evaluate
# -------------------------------------------------------------
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)

print("\n" + "=" * 60)
print(f"RANDOM FOREST ACCURACY: {acc:.4f} ({acc * 100:.1f}%)")
print("=" * 60)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -------------------------------------------------------------
# 6. Confusion Matrix
# -------------------------------------------------------------
plt.figure(figsize=(6, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Basic Routine", "Active Treatment"],
            yticklabels=["Basic Routine", "Active Treatment"])
plt.title("Confusion Matrix (Random Forest — From Scratch)")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.tight_layout()
plt.savefig("random_forest_confusion.png", dpi=150)
print("\nConfusion matrix saved as random_forest_confusion.png")

# -------------------------------------------------------------
# 7. Save the model
# -------------------------------------------------------------
model_data = {
    "model": model,
    "skin_map": skin_map,
    "feature_cols": feature_cols
}
joblib.dump(model_data, ".gitignore/models/basic_vs_active_rf.pkl")
print("\nModel saved as .gitignore/models/basic_vs_active_rf.pkl")

# -------------------------------------------------------------
# 8. Feature Importance
# -------------------------------------------------------------
print("\nFeature Importance:")
for feat, imp in zip(feature_cols, model.feature_importances_):
    print(f"  {feat:20s} : {imp:.4f}")

print("\nDONE! Random Forest (from scratch) is fully trained and working!")