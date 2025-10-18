from sklearn.model_selection import train_test_split

# ทดสอบ
files = [1,2,3,4,5]
train, val = train_test_split(files, test_size=0.2, random_state=42)
print(train, val)
