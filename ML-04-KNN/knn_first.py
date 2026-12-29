import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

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

# 3) สร้าง KNN ที่ดูเพื่อนบ้าน 5 เครื่อง
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)               # จำมือถือชุดสอน 1,600 เครื่อง

# 4) ให้ทายชุดทดสอบ แล้วเทียบกับเฉลย
score = model.score(X_test, y_test)
print("ความแม่นยำ:", round(score, 3))