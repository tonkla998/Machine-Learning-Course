# ===== นำเข้าเครื่องมือ =====
import subprocess                 # ใช้สั่งรันไฟล์ Python อื่น
import sys                        # sys.executable = ตำแหน่ง python ที่ใช้อยู่ตอนนี้

# ===== รายชื่อไฟล์ เรียงตามลำดับขั้นตอน =====
steps = [
    "load_data.py",       # 1) อ่านข้อมูล
    "plot_data.py",       # 2) วาดกราฟสำรวจ
    "preprocess.py",      # 3) แบ่งข้อมูลเทรน/ทดสอบ
    "decision_tree.py",   # 4) ต้นไม้ baseline
    "fine_tune.py",       # 5) จูนด้วย GridSearchCV
    "dt_test.py",         # 6) วัดผลกับชุดทดสอบ
]

# ===== รันทีละไฟล์ =====
for step in steps:
    print(f"\n========== {step} ==========")         # พิมพ์หัวข้อคั่นแต่ละขั้น
    subprocess.run([sys.executable, step], check=True)  # check=True = ถ้าไฟล์ไหน error ให้หยุดทันที