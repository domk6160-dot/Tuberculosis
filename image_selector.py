import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path
from PIL import Image
import cv2
import numpy as np

# เก็บรายการไฟล์ที่เลือกไว้
selected_files = []

# ---------- ฟังก์ชันตรวจว่าเป็นไฟล์รูปภาพจริง ----------
def is_image_file(filepath):
    try:
        with Image.open(filepath) as img:
            img.verify()  # ตรวจสอบว่าเป็นภาพจริง
        return True
    except Exception:
        return False

# ---------- ฟังก์ชันตรวจว่าเป็น X-ray ปอด ----------
def is_chest_xray(filepath):
    try:
        image = cv2.imread(filepath)
        if image is None:
            return False

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_intensity = np.mean(gray)
        # เงื่อนไขง่าย ๆ ตรวจภาพ X-ray ปอด
        if 40 < mean_intensity < 200:
            return True
        return False
    except Exception:
        return False

# ---------- ฟังก์ชันเลือกไฟล์ ----------
def select_images():
    global selected_files

    root = tk.Tk()
    root.withdraw()  # ซ่อนหน้าต่างหลัก

    files = filedialog.askopenfilenames(
        title="เลือกภาพ",
        filetypes=[("Image files", "*.jpg *.png *.jpeg")]
    )

    root.destroy()

    if not files:
        return selected_files

    valid_files = []
    for f in files:
        fname = Path(f).name

        if not is_image_file(f):
            messagebox.showwarning("⚠️ Warning", f"{fname} ไม่ใช่ไฟล์รูปภาพที่รองรับ")
            continue

        if not is_chest_xray(f):
            messagebox.showwarning("⚠️ Warning", f"{fname} ไม่ใช่ภาพ X-ray ปอด")
            continue

        valid_files.append(f)

    selected_files.extend(valid_files)
    selected_files = list(set(selected_files))  # ลบไฟล์ซ้ำ

    return selected_files
