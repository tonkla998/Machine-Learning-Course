import pandas as pd

train = pd.read_csv("data/train_split.csv")   # มือถือที่ใช้สอน
test = pd.read_csv("data/test_split.csv")     # มือถือที่ใช้ทดสอบ

print("ชุดสอน:", train.shape)
print("ชุดทดสอบ:", test.shape)