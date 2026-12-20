import pandas as pd

# อ่านไฟล์ CSV เข้ามาเป็นตาราง (DataFrame)
df = pd.read_csv("data/train.csv")

# ตารางมีกี่แถว กี่คอลัมน์
print("ขนาดข้อมูล:", df.shape)

# ดู 5 แถวแรก
print(df.head())

# เช็กว่ามีค่าว่างไหม
print("ค่าว่างทั้งหมด:", df.isnull().sum().sum())

# คำตอบ (price_range) มีแต่ละกลุ่มกี่เครื่อง
print(df["price_range"].value_counts())