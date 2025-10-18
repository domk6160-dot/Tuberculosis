# split_dataset.py
from pathlib import Path
import shutil, random

def split_data(src_root, dst_root, train_frac=0.7, val_frac=0.2):
    src_root = Path(src_root)
    dst_root = Path(dst_root)
    for cls in [p for p in src_root.iterdir() if p.is_dir()]:
        files = list(cls.glob('*'))
        random.shuffle(files)
        n = len(files)
        t = int(n*train_frac)
        v = int(n*val_frac)
        splits = {
            'train': files[:t],
            'val': files[t:t+v],
            'test': files[t+v:]
        }
        for split_name, file_list in splits.items():
            outdir = dst_root / split_name / cls.name
            outdir.mkdir(parents=True, exist_ok=True)
            for f in file_list:
                shutil.copy(f, outdir / f.name)

if __name__ == '__main__':
    split_data('data/raw', 'data')
