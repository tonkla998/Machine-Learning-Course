import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

# 1) อ่านข้อมูล แล้วแยกโจทย์กับเฉลย
train = pd.read_csv("data/train_split.csv")
test = pd.read_csv("data/test_split.csv")
X_train, y_train = train.drop(columns=["price_range"]), train["price_range"]
X_test, y_test = test.drop(columns=["price_range"]), test["price_range"]

# 2) สร้าง KNN ด้วย K ที่ดีที่สุดจาก choose_k.py
model = KNeighborsClassifier(n_neighbors=15)
model.fit(X_train, y_train)

# 3) วัดผลกับชุดทดสอบ
pred = model.predict(X_test)
print("ความแม่นยำ:", round(model.score(X_test, y_test), 3))
print(classification_report(y_test, pred,
                            target_names=["0 Low", "1 Medium", "2 High", "3 Very high"]))

# 4) วาดตารางว่าทายถูก/ผิดเป็นกลุ่มไหน
ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues")
plt.title("Confusion Matrix (KNN, K=15)")
plt.savefig("figures/confusion_matrix.png")
plt.show()