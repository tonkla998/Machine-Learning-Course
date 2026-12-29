import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score

# 1) อ่านเฉพาะชุดสอน
train = pd.read_csv("data/train_split.csv")
X_train = train.drop(columns=["price_range"])
y_train = train["price_range"]

# 2) ลอง K ทีละค่า
k_list = [1, 3, 5, 7, 9, 11, 15, 21, 31]
scores = []

for k in k_list:
    model = KNeighborsClassifier(n_neighbors=k)
    score = cross_val_score(model, X_train, y_train, cv=5).mean()   # เฉลี่ย 5 รอบ
    scores.append(score)
    print("K =", k, " ความแม่นยำ:", round(score, 3))

# 3) หา K ที่ได้คะแนนสูงสุด
best_k = k_list[scores.index(max(scores))]
print("K ที่ดีที่สุด:", best_k)

# 4) วาดกราฟ
os.makedirs("figures", exist_ok=True)
plt.plot(k_list, scores, marker="o")
plt.title("Accuracy for each K")
plt.xlabel("K")
plt.ylabel("CV accuracy")
plt.savefig("figures/choose_k.png")
plt.show()