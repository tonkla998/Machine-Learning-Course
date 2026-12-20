# ML-03 Mobile Price Classification (Decision Tree)

ใบงานที่ 3 วิชา Machine Learning (04-624-201) — จำแนกช่วงราคามือถือจากสเปก ด้วย Decision Tree

## ข้อมูลนำเข้า
- ชุดข้อมูล: [Mobile Price Classification (Kaggle)](https://www.kaggle.com/datasets/iabhishekofficial/mobile-price-classification) ใช้ไฟล์ `train.csv`
- มือถือ 2,000 เครื่อง, สเปก 20 คอลัมน์ (เช่น ram, battery_power, px_height)
- คำตอบ `price_range`: 0 = ถูก, 1 = กลาง, 2 = แพง, 3 = แพงมาก (กลุ่มละ 500 เครื่อง สมดุล)
- ไม่มีค่าว่าง

## ผังงาน
```mermaid
flowchart TD
    A[อ่านข้อมูล train.csv] --> B[สำรวจข้อมูล: ค่าว่าง / จำนวนแต่ละคลาส / กราฟ]
    B --> C[แยก X = สเปก 20 คอลัมน์, y = price_range]
    C --> D[แบ่งข้อมูล 80% เทรน / 20% ทดสอบ แบบ stratified]
    D --> E[สร้าง Decision Tree baseline]
    E --> F[จูนด้วย GridSearchCV 5-fold]
    F --> G[วัดผลกับชุดทดสอบ: Accuracy, Precision, Recall, F1]
    G --> H[สรุปและอภิปรายผล]
```

## การเตรียมข้อมูล
- ไม่มีค่าว่าง จึงไม่ต้องลบหรือเติมข้อมูล
- ไม่ต้องปรับมาตราส่วน (scaling) เพราะ Decision Tree แบ่งข้อมูลด้วยคำถาม "ค่า ≤ เท่านี้ไหม" จึงไม่ขึ้นกับหน่วยของแต่ละคอลัมน์
- แบ่ง train/test 80/20 แบบ stratified, `random_state=42`

## วิธีใช้งาน
1. ติดตั้งไลบรารี: `pip install -r requirements.txt`
2. โหลด `train.csv` จาก Kaggle มาไว้ที่ `data/train.csv`
3. รันทั้งหมด: `python run_proj.py`

| ไฟล์ | หน้าที่ |
|---|---|
| `load_data.py` | อ่านข้อมูล ดูขนาด ค่าว่าง จำนวนแต่ละคลาส |
| `plot_data.py` | วาดกราฟ correlation และ boxplot |
| `preprocess.py` | แบ่งข้อมูลเทรน/ทดสอบ |
| `decision_tree.py` | ต้นไม้ baseline (ค่าเริ่มต้น) |
| `fine_tune.py` | จูนด้วย GridSearchCV |
| `dt_test.py` | วัดผลและเปรียบเทียบโมเดล |
| `run_proj.py` | รันทุกขั้นตามลำดับ |

## ผลการทดลอง
| Model | Train acc | Test acc | Depth | Leaves |
|---|---|---|---|---|
| Baseline | 1.000 | 0.830 | 11 | 158 |
| Tuned | 0.942 | 0.875 | 7 | 79 |

ค่าที่ดีที่สุดจากการจูน: `criterion=entropy, max_depth=7, min_samples_leaf=5` (CV accuracy = 0.845)

**รายงานของโมเดลที่จูนแล้ว (ชุดทดสอบ 400 เครื่อง)**

| กลุ่มราคา | Precision | Recall | F1-score |
|---|---|---|---|
| 0 ถูก | 0.91 | 0.96 | 0.94 |
| 1 กลาง | 0.86 | 0.77 | 0.81 |
| 2 แพง | 0.81 | 0.83 | 0.82 |
| 3 แพงมาก | 0.92 | 0.94 | 0.93 |
| **เฉลี่ย (macro)** | **0.87** | **0.88** | **0.87** |

![Correlation](figures/correlation.png)
![RAM by price](figures/ram_by_price.png)
![Tree](figures/tree_baseline.png)
![Confusion Matrix](figures/confusion_matrix.png)

## อภิปรายผล
- **RAM สำคัญที่สุด** (ความสำคัญ 61%) และเป็นคำถามแรกของต้นไม้ (`ram <= 2231.5`) รองลงมาคือ battery_power, px_height และ px_width สี่ตัวนี้รวมกันประมาณ 90% ส่วนสเปกอื่น เช่น กล้อง บลูทูธ 4G แทบไม่มีผลกับราคา
- **Baseline overfit:** Train accuracy 1.000 แต่ Test accuracy 0.830 ต้นไม้ลึก 11 ชั้น 158 ใบ จำข้อมูลเทรนแทนที่จะเรียนหลัก
- **การจูนช่วยได้จริง:** Test accuracy เพิ่มจาก 0.830 เป็น 0.875 แม้ Train accuracy จะลดลงเหลือ 0.942 ช่องว่างระหว่าง Train กับ Test ลดจาก 0.170 เหลือ 0.067 และต้นไม้เล็กลงครึ่งหนึ่ง (158 → 79 ใบ) ทำให้อ่านและอธิบายได้ง่ายขึ้น
- **ทายผิดเฉพาะกลุ่มที่อยู่ติดกัน:** ใน Confusion Matrix ไม่มีการทายข้ามกลุ่มเลย (เช่น ถูก ↔ แพง เป็น 0) เพราะช่วง RAM ของกลุ่มข้างเคียงทับกัน
- **CV accuracy (0.845) ใกล้เคียงกับ Test accuracy (0.875):** แสดงว่าผลบนชุดทดสอบไม่ได้ฟลุก โมเดลน่าจะทำงานได้ราว 85–88% กับข้อมูลใหม่ (Test สูงกว่าเล็กน้อยเป็นความผันผวนปกติจากการสุ่มแบ่งข้อมูล)

## ข้อจำกัด
- Decision Tree ต้นเดียวไวต่อข้อมูล เปลี่ยนข้อมูลนิดเดียวต้นไม้อาจเปลี่ยนไปมาก
- แบ่งข้อมูลด้วยเส้นตรงตั้งฉากกับแกนเท่านั้น จึงจับความสัมพันธ์ที่ซับซ้อนได้ไม่ดี
- ข้อมูลมีแค่ 2,000 เครื่อง และไม่มียี่ห้อหรือปีที่วางขาย

## แนวทางการประยุกต์ใช้
- ช่วยตั้งราคาสินค้าใหม่ให้เหมาะกับสเปก
- ร้านมือถือมือสองใช้ประเมินช่วงราคาเบื้องต้น
- ต่อยอดด้วย Random Forest ซึ่งรวมต้นไม้หลายต้น เพื่อลดปัญหา overfit
