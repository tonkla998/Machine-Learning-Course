# ===== นำเข้าเครื่องมือ =====
import os                                # os = จัดการไฟล์/โฟลเดอร์ในเครื่อง
import pandas as pd                      # pandas = จัดการข้อมูลแบบตาราง
import matplotlib.pyplot as plt          # matplotlib = วาดกราฟ

# ===== 1) อ่านข้อมูลและเตรียมโฟลเดอร์เก็บรูป =====
df = pd.read_csv("data/train.csv")       # อ่านข้อมูลมือถือ 2000 เครื่อง
os.makedirs("figures", exist_ok=True)    # สร้างโฟลเดอร์ figures (ถ้ามีอยู่แล้วก็ไม่ error)

# ===== 2) กราฟที่ 1: Correlation =====
# df.corr() = คำนวณความสัมพันธ์ระหว่างทุกคอลัมน์ (ค่า -1 ถึง 1)
# ["price_range"] = เลือกดูเฉพาะความสัมพันธ์กับราคา
# .drop("price_range") = ตัดตัวมันเองออก (ราคากับราคา = 1 เสมอ ไม่มีประโยชน์)
# .sort_values() = เรียงจากน้อยไปมาก
corr = df.corr()["price_range"].drop("price_range").sort_values()

corr.plot(kind="barh", figsize=(7, 6))   # วาดกราฟแท่งแนวนอน (barh = bar horizontal)
plt.title("Correlation with price_range")  # ชื่อกราฟ (ใช้อังกฤษ เพราะ matplotlib แสดงไทยไม่ได้)
plt.tight_layout()                       # จัดระยะไม่ให้ชื่อคอลัมน์ถูกตัด
plt.savefig("figures/correlation.png")   # บันทึกรูป
plt.show()                               # แสดงรูป (ต้องปิดหน้าต่างก่อน กราฟถัดไปถึงจะขึ้น)

# ===== 3) กราฟที่ 2: Boxplot RAM แยกตามกลุ่มราคา =====
# column="ram" = ค่าที่จะดู, by="price_range" = แยกเป็นกล่องตามกลุ่มราคา
df.boxplot(column="ram", by="price_range")
plt.title("RAM by price_range")          # ชื่อกราฟ
plt.suptitle("")                         # ลบหัวข้ออัตโนมัติที่ pandas ใส่มาให้ (ซ้ำซ้อน)
plt.savefig("figures/ram_by_price.png")  # บันทึกรูป
plt.show()                               # แสดงรูป