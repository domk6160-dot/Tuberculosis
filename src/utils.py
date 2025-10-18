import shutil
from pathlib import Path

def copy_selected_images(src_dir, dst_dir, prefix="", exts=(".png", ".jpg", ".jpeg"), select_limit=None):
    """
    Copy images จาก src_dir → dst_dir โดยเลือกเฉพาะบางไฟล์ตาม select_limit
    """
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    files = [f for f in src_dir.glob("*") if f.suffix.lower() in exts]
    files = sorted(files)

    if select_limit is not None:
        files = files[:select_limit]

    for img in files:
        new_name = f"{prefix}{img.name}"
        shutil.copy2(img, dst_dir / new_name)

    print(f"✅ Copied {len(files)} images from {src_dir} → {dst_dir}")
