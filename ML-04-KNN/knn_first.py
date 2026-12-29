import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1) อ่านข้อมูล
train = pd.read_csv("data/train_split.csv")   # มือถือที่ใช้สอน
test = pd.read_csv("data/test_split.csv")     # มือถือที่ใช้ทดสอบ

print("ชุดสอน:", train.shape)
print("ชุดทดสอบ:", test.shape)

# 2) แยกโจทย์ (X = สเปก) กับเฉลย (y = กลุ่มราคา)
X_train = train.drop(columns=["price_range"])
y_train = train["price_range"]
X_test = test.drop(columns=["price_range"])
y_test = test["price_range"]

# 3) KNN แบบไม่ปรับสเกล
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
score = model.score(X_test, y_test)
print("ไม่ปรับสเกล:", round(score, 3))

# 4) KNN แบบปรับสเกล
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)   # เรียนรู้สเกลจากชุดสอน แล้วปรับ
X_test_scaled = scaler.transform(X_test)         # ใช้สเกลเดิมปรับชุดทดสอบ

model_scaled = KNeighborsClassifier(n_neighbors=5)
model_scaled.fit(X_train_scaled, y_train)
score_scaled = model_scaled.score(X_test_scaled, y_test)
print("ปรับสเกล:", round(score_scaled, 3))