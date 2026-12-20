# ===== นำเข้าเครื่องมือที่ต้องใช้ =====
import pandas as pd                      # pandas = จัดการข้อมูลแบบตาราง
import matplotlib.pyplot as plt          # matplotlib = วาดกราฟ/รูป
from sklearn.tree import DecisionTreeClassifier, plot_tree  # ตัวสร้างต้นไม้ + ตัววาดต้นไม้
from sklearn.metrics import accuracy_score                  # ตัวคำนวณว่าทายถูกกี่ %

# ===== 1) อ่านข้อมูลที่แบ่งไว้แล้วจาก preprocess.py =====
train = pd.read_csv("data/train_split.csv")   # ชุดเทรน 1600 เครื่อง (ไว้ให้โมเดลเรียน)
test = pd.read_csv("data/test_split.csv")     # ชุดทดสอบ 400 เครื่อง (ไว้วัดผล)

# แยกโจทย์ (X) กับคำตอบ (y)
X_train = train.drop(columns=["price_range"])  # X = สเปก 20 คอลัมน์ (ตัดคอลัมน์คำตอบออก)
y_train = train["price_range"]                 # y = คำตอบ กลุ่มราคา 0-3
X_test = test.drop(columns=["price_range"])    # ทำแบบเดียวกันกับชุดทดสอบ
y_test = test["price_range"]

# ===== 2) สร้างต้นไม้ แล้วให้เรียนรู้ =====
model = DecisionTreeClassifier(random_state=42)  # สร้างต้นไม้เปล่า ๆ ใช้ค่าเริ่มต้นทั้งหมด
model.fit(X_train, y_train)                      # fit = เรียนรู้: ดูสเปก + คำตอบ แล้วสร้างคำถามแบ่งข้อมูล

# ===== 3) ให้ทาย แล้ววัดความแม่น =====
train_pred = model.predict(X_train)   # ให้ทายชุดเทรน (ข้อที่เคยเห็นแล้ว)
test_pred = model.predict(X_test)     # ให้ทายชุดทดสอบ (ข้อที่ไม่เคยเห็น)

train_acc = accuracy_score(y_train, train_pred)  # เทียบคำตอบจริงกับที่ทาย → ได้สัดส่วนที่ถูก
test_acc = accuracy_score(y_test, test_pred)

print("Train accuracy:", round(train_acc, 3))  # round(..., 3) = ปัดทศนิยม 3 ตำแหน่ง
print("Test accuracy :", round(test_acc, 3))   # ถ้า train สูงกว่า test มาก = overfit

# ===== 4) ดูขนาดของต้นไม้ =====
print("ความลึก:", model.get_depth())       # ต้นไม้มีกี่ชั้น (ถามต่อกันลึกสุดกี่คำถาม)
print("จำนวนใบ:", model.get_n_leaves())    # มีปลายทาง (คำตอบ) ทั้งหมดกี่จุด

# ===== 5) ดูว่าต้นไม้ใช้สเปกตัวไหนมากที่สุด =====
importance = pd.Series(model.feature_importances_,  # ค่าความสำคัญของแต่ละคอลัมน์ (รวมกัน = 1)
                       index=X_train.columns)        # ใส่ชื่อคอลัมน์กำกับ
print(importance.sort_values(ascending=False).head(5))  # เรียงจากมากไปน้อย แสดง 5 อันดับแรก

# ===== 6) วาดรูปต้นไม้ =====
plt.figure(figsize=(14, 6))          # กำหนดขนาดรูป (กว้าง 14, สูง 6)
plot_tree(model,
          max_depth=2,               # วาดแค่ 2 ชั้นบน (ทั้งต้นใหญ่เกินจะอ่านออก)
          feature_names=X_train.columns,       # แสดงชื่อสเปกในกล่องคำถาม
          class_names=["0", "1", "2", "3"],    # ชื่อกลุ่มราคา
          filled=True,               # ระบายสีกล่องตามกลุ่มที่เป็นส่วนใหญ่
          fontsize=9)                # ขนาดตัวอักษร
plt.savefig("figures/tree_baseline.png")  # บันทึกรูปไว้ใส่ README
plt.show()                                # แสดงรูปขึ้นมาบนจอ
