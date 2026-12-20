import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# 1) อ่านข้อมูลที่แบ่งไว้แล้ว
train = pd.read_csv("data/train_split.csv")
test = pd.read_csv("data/test_split.csv")

X_train = train.drop(columns=["price_range"])
y_train = train["price_range"]
X_test = test.drop(columns=["price_range"])
y_test = test["price_range"]

# 2) สร้างต้นไม้แล้วให้เรียนจากชุดเทรน
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 3) ให้ทายทั้งชุดเทรนและชุดทดสอบ
train_acc = accuracy_score(y_train, model.predict(X_train))
test_acc = accuracy_score(y_test, model.predict(X_test))
print("Train accuracy:", round(train_acc, 3))
print("Test accuracy :", round(test_acc, 3))

# 4) ต้นไม้ใหญ่แค่ไหน
print("ความลึก:", model.get_depth())
print("จำนวนใบ:", model.get_n_leaves())

# 5) ต้นไม้ใช้สเปกตัวไหนมากที่สุด
importance = pd.Series(model.feature_importances_, index=X_train.columns)
print(importance.sort_values(ascending=False).head(5))

# 6) วาดต้นไม้แค่ 2 ชั้นบนสุด (ทั้งต้นใหญ่เกินจะอ่านได้)
plt.figure(figsize=(14, 6))
plot_tree(model, max_depth=2, feature_names=X_train.columns,
          class_names=["0", "1", "2", "3"], filled=True, fontsize=9)
plt.savefig("figures/tree_baseline.png")
plt.show()