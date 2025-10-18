import tkinter as tk
from tkinter import messagebox, filedialog, ttk
from pathlib import Path
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image, ImageTk
import numpy as np
import tensorflow as tf
import threading

# ---------- โหลดโมเดล ----------
MODEL_PATH = "tb_xray_detector.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
except Exception as e:
    model = None
    print("⚠️ ไม่พบโมเดลสำหรับตรวจ TB:", e)

IMG_SIZE = (224, 224)

# ---------- ฟังก์ชันตรวจว่าเป็นไฟล์รูปภาพจริง ----------
def is_image_file(filepath):
    try:
        with Image.open(filepath) as img:
            img.verify()
        return True
    except Exception:
        return False

# ---------- ฟังก์ชันตรวจว่าเป็น X-ray ปอด ----------
def is_chest_xray(image):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        contrast = gray.std()
        if contrast < 20:
            return False
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_norm = hist.ravel() / hist.sum()
        cumulative_sum = np.cumsum(hist_norm)
        if cumulative_sum[200] < 0.8:
            return False
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges) / edges.size
        if edge_density < 0.01:
            return False
        return True
    except Exception:
        return False

# ---------- ฟังก์ชันเลือกไฟล์ ----------
def select_images():
    file_paths = filedialog.askopenfilenames(
        title="เลือกไฟล์รูปภาพ X-ray ปอด",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff")]
    )
    return list(file_paths)

# ---------- ฟังก์ชันสร้าง DataFrame ----------
def make_df(file_list):
    valid_files = []
    for f in file_list:
        fname = Path(f).name
        if not is_image_file(f):
            messagebox.showwarning("⚠️ Warning", f"{fname} ไม่ใช่ไฟล์รูปภาพที่รองรับ")
            continue
        image = cv2.imread(f)
        if image is None:
            messagebox.showwarning("⚠️ Warning", f"{fname} ไม่สามารถเปิดได้")
            continue
        if not is_chest_xray(image):
            messagebox.showwarning("⚠️ Warning", f"{fname} ไม่ใช่ภาพ X-ray ปอด")
            continue
        valid_files.append(f)
    if not valid_files:
        return None
    df = pd.DataFrame(valid_files, columns=['path'])
    df['fname'] = df['path'].apply(lambda x: Path(x).name)
    df['label'] = df['path'].apply(lambda x: Path(x).stem)
    return df[['path', 'fname', 'label']]

# ---------- ฟังก์ชันทำนาย TB ----------
def predict_tb(img_path):
    if model is None:
        return "Unknown", 0.0
    try:
        img = tf.keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
        img_array = tf.keras.preprocessing.image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
        pred = model.predict(img_array, verbose=0)[0][0]
        if pred > 0.5:
            return "Tuberculosis", float(pred)
        else:
            return "Normal", float(1 - pred)
    except Exception:
        return "Error", 0.0

# ---------- ฟังก์ชันแสดงภาพ ----------
def show_data(df_data):
    if df_data is None or df_data.empty:
        messagebox.showwarning("⚠️ Warning", "ไม่มีข้อมูลสำหรับแสดงผล")
        return
    for i, row in df_data.iterrows():
        img_path = row['path']
        image = cv2.imread(img_path)
        if image is None:
            continue
        image = cv2.cvtColor(cv2.resize(image, (256, 256)), cv2.COLOR_BGR2RGB)
        result, conf = predict_tb(img_path)
        plt.figure()
        plt.imshow(image)
        plt.title(f"{row['fname']} → {result} ({conf:.2f})")
        plt.axis("off")
        plt.show() # คำสั่งนี้ต้องทำงานบน Main Thread เท่านั้น

# ---------- ฟังก์ชันเลือกไฟล์และสร้าง CSV ----------
def load_files(progress=None):
    file_list = select_images()
    if not file_list:
        # ไม่ต้องแสดง messagebox ที่นี่ เพราะอาจถูกเรียกจากเธรดรอง
        return None
    if progress: progress['value'] = 10
    df_data = make_df(file_list)
    if df_data is None or df_data.empty:
        if progress: progress['value'] = 0
        return None
    if progress: progress['value'] = 70
    df_data.to_csv("xray_data.csv", index=False, encoding="utf-8-sig")
    if progress: progress['value'] = 100
    messagebox.showinfo("✅ สำเร็จ", f"สร้างไฟล์ xray_data.csv เรียบร้อยแล้ว ({len(df_data)} ไฟล์)")
    return df_data

# ---------- GUI ----------
class App:
    def __init__(self, root):
        self.root = root
        self.root.title("🏥 X-ray TB Detector")
        self.root.geometry("500x400")
        self.root.configure(bg="#f0f4f7")

        style = ttk.Style()
        style.configure("TButton", font=("Arial", 12), padding=8, background="#3498db", foreground="black")
        style.map("TButton", background=[("active", "#2980b9")], foreground=[("active", "white")])

        tk.Label(root, text="🏥 X-ray TB Detection", font=("Arial", 18, "bold"), bg="#f0f4f7", fg="#2c3e50").pack(pady=20)
        ttk.Button(root, text="📂 เลือกไฟล์ X-ray", command=self.select_files).pack(pady=10, ipadx=10, ipady=5)
        ttk.Button(root, text="🔍 แสดงภาพและผลวิเคราะห์", command=self.show_sample).pack(pady=10, ipadx=10, ipady=5)
        ttk.Button(root, text="❌ ออกจากโปรแกรม", command=root.destroy).pack(pady=10, ipadx=10, ipady=5)

        self.progress = ttk.Progressbar(root, orient="horizontal", length=300, mode="determinate")
        self.progress.pack(pady=20)
        
        self.df_data = None

    def select_files(self):
        self.df_data = None 
        self.progress['value'] = 0
        threading.Thread(target=self._select_files_thread, daemon=True).start()

    def _select_files_thread(self):
        result_df = load_files(progress=self.progress)
        if result_df is None:
            # ตรวจสอบว่าผู้ใช้ไม่ได้เลือกไฟล์หรือไม่
            # ถ้า `select_images()` คืนค่า list ว่าง `load_files` จะ return None
            # ในกรณีนี้ ไม่ต้องแสดงข้อความใดๆ เพราะผู้ใช้แค่กดยกเลิก
            # แต่ถ้ามีไฟล์แต่ไม่ผ่านเงื่อนไข `make_df` จะแสดง warning เอง
            pass
        self.df_data = result_df

    def show_sample(self):
        if self.df_data is None or self.df_data.empty:
            messagebox.showwarning("⚠️ Warning", "ยังไม่มีข้อมูลไฟล์ X-ray กรุณาเลือกไฟล์ก่อน")
        else:
            # --- จุดที่แก้ไข ---
            # เรียกใช้ฟังก์ชันแสดงภาพบนเธรดหลักโดยตรง
            # เพื่อป้องกัน RuntimeError
            show_data(self.df_data.copy())

# ---------- รัน GUI ----------
if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()