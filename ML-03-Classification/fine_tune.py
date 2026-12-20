# ===== นำเข้าเครื่องมือ =====
import os                                              # จัดการโฟลเดอร์
import joblib                                          # บันทึกโมเดลเป็นไฟล์ (มากับ scikit-learn)
import pandas as pd                                    # จัดการข้อมูลแบบตาราง
from sklearn.tree import DecisionTreeClassifier        # ตัวสร้างต้นไม้
from sklearn.model_selection import GridSearchCV       # ตัวลองค่าตั้งค่าทุกแบบให้อัตโนมัติ
from sklearn.metrics import accuracy_score             # ตัวคำนวณ % ที่ทายถูก

# ===== 1) อ่านชุดเทรน =====
# ขั้นนี้ใช้แค่ชุดเทรน ชุดทดสอบเก็บไว้ใช้ครั้งเดียวตอนท้าย (dt_test.py)
train = pd.read_csv("data/train_split.csv")
X_train = train.drop(columns=["price_range"])   # X = สเปก 20 คอลัมน์
y_train = train["price_range"]                  # y = กลุ่มราคา 0-3

# ===== 2) กำหนดค่าที่จะลอง =====
param_grid = {
    "criterion": ["gini", "entropy"],          # วิธีวัดความปน (2 แบบ)
    "max_depth": [3, 5, 7, 9, 11, None],       # ความลึกสูงสุด (None = ไม่จำกัด)
    "min_samples_leaf": [1, 5, 10, 20],        # แต่ละใบต้องมีมือถืออย่างน้อยกี่เครื่อง
}
# รวมทั้งหมด 2 x 6 x 4 = 48 แบบ

# ===== 3) ลองทุกแบบด้วย Cross-Validation =====
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),   # ต้นไม้ที่จะจูน
    param_grid,                                # ค่าที่จะลอง
    cv=5,                                      # แบ่งชุดเทรนเป็น 5 ส่วน สลับกันเป็นข้อสอบย่อย
    scoring="accuracy",                        # ใช้ accuracy ตัดสินว่าแบบไหนดีที่สุด
)
grid.fit(X_train, y_train)                     # เริ่มลอง (48 แบบ x 5 รอบ = 240 ต้น)

# ===== 4) ดูผล =====
print("ค่าที่ดีที่สุด:", grid.best_params_)
print("CV accuracy:", round(grid.best_score_, 3))   # ค่าเฉลี่ยจากข้อสอบย่อย 5 รอบ

best = grid.best_estimator_                    # ต้นไม้ที่ดีที่สุด (เทรนใหม่บนชุดเทรนทั้งหมดแล้ว)
print("Train accuracy:", round(accuracy_score(y_train, best.predict(X_train)), 3))
print("ความลึก:", best.get_depth())
print("จำนวนใบ:", best.get_n_leaves())

# ===== 5) บันทึกโมเดลไว้ใช้ใน dt_test.py =====
os.makedirs("models", exist_ok=True)           # สร้างโฟลเดอร์ models
joblib.dump(best, "models/tuned_tree.pkl")     # บันทึกต้นไม้เป็นไฟล์ ไม่ต้องเทรนใหม่
print("บันทึกโมเดลเรียบร้อย")