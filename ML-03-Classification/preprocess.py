import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/train.csv")

# แยกโจทย์ (X) กับคำตอบ (y)
X = df.drop(columns=["price_range"])
y = df["price_range"]

# แบ่ง 80% เทรน / 20% ทดสอบ
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # ชุดทดสอบ 20%
    stratify=y,         # ให้ทุกกลุ่มราคามีสัดส่วนเท่าเดิม
    random_state=42     # สุ่มแบบเดิมทุกครั้งที่รัน
)

print("ชุดเทรน:", X_train.shape)
print("ชุดทดสอบ:", X_test.shape)
print("จำนวนแต่ละกลุ่มในชุดทดสอบ:")
print(y_test.value_counts())

# บันทึกเป็นไฟล์ เพื่อให้ขั้นต่อไปใช้ข้อมูลชุดเดียวกัน
pd.concat([X_train, y_train], axis=1).to_csv("data/train_split.csv", index=False)
pd.concat([X_test, y_test], axis=1).to_csv("data/test_split.csv", index=False)
print("บันทึกไฟล์เรียบร้อย")