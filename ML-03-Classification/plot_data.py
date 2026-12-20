import os
import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/train.csv")
os.makedirs("figures", exist_ok=True)   # สร้างโฟลเดอร์เก็บรูป

# กราฟ 1: แต่ละคอลัมน์สัมพันธ์กับราคาแค่ไหน
corr = df.corr()["price_range"].drop("price_range").sort_values()
corr.plot(kind="barh", figsize=(7, 6))
plt.title("Correlation with price_range")
plt.tight_layout()
plt.savefig("figures/correlation.png")
plt.show()

# กราฟ 2: RAM ของมือถือแต่ละกลุ่มราคา
df.boxplot(column="ram", by="price_range")
plt.title("RAM by price_range")
plt.suptitle("")
plt.savefig("figures/ram_by_price.png")
plt.show()