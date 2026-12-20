# ===== นำเข้าเครื่องมือ =====
import joblib                                          # โหลดโมเดลที่บันทึกไว้
import pandas as pd                                    # จัดการข้อมูลแบบตาราง
import matplotlib.pyplot as plt                        # วาดกราฟ
from sklearn.tree import DecisionTreeClassifier        # ใช้สร้าง baseline ใหม่เพื่อเทียบ
from sklearn.metrics import (accuracy_score,           # % ที่ทายถูก
                             classification_report,    # ตาราง precision / recall / f1
                             ConfusionMatrixDisplay)   # วาดตารางว่าทายถูก/ผิดเป็นกลุ่มไหน

# ===== 1) อ่านข้อมูล =====
train = pd.read_csv("data/train_split.csv")
test = pd.read_csv("data/test_split.csv")
X_train, y_train = train.drop(columns=["price_range"]), train["price_range"]
X_test, y_test = test.drop(columns=["price_range"]), test["price_range"]

# ===== 2) เตรียมโมเดล 2 ตัว =====
baseline = DecisionTreeClassifier(random_state=42)   # baseline: ค่าเริ่มต้น (เหมือน decision_tree.py)
baseline.fit(X_train, y_train)
tuned = joblib.load("models/tuned_tree.pkl")         # ตัวที่จูนแล้ว (จาก fine_tune.py)

models = {"Baseline": baseline, "Tuned": tuned}

# ===== 3) ตารางเปรียบเทียบ =====
rows = []
for name, m in models.items():                       # วนทีละโมเดล
    rows.append({
        "Model": name,
        "Train acc": round(accuracy_score(y_train, m.predict(X_train)), 3),
        "Test acc": round(accuracy_score(y_test, m.predict(X_test)), 3),
        "Depth": m.get_depth(),                      # ความลึก
        "Leaves": m.get_n_leaves(),                  # จำนวนใบ
    })
print(pd.DataFrame(rows).to_string(index=False))     # แสดงเป็นตาราง

# ===== 4) รายงานละเอียดของตัวที่จูนแล้ว =====
# precision = ทายว่ากลุ่มนี้ ถูกจริงกี่ %
# recall    = ของจริงกลุ่มนี้ ทายเจอกี่ %
# f1-score  = ค่าเฉลี่ยของสองค่าบน (ใช้ดูภาพรวม)
print(classification_report(y_test, tuned.predict(X_test),
                            target_names=["0 Low", "1 Medium", "2 High", "3 Very high"]))

# ===== 5) Confusion Matrix =====
# แถว = คำตอบจริง, คอลัมน์ = ที่โมเดลทาย, เส้นทแยง = ทายถูก
ConfusionMatrixDisplay.from_estimator(tuned, X_test, y_test, cmap="Blues")
plt.title("Confusion Matrix (Tuned Tree)")
plt.savefig("figures/confusion_matrix.png")
plt.show()