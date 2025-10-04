import os

# 读取图片名字文件
with open('./dataset/RGB/nju2000/NJ4K_25%_val.txt', 'r') as f:
    image_names = [line.strip() for line in f.readlines()]

    
   
# 遍历图片文件夹
image_folder = './dataset/RGB/nju2000/LR'
available_images = os.listdir(image_folder)

# 查找匹配的图片
for name in available_images:
    if name not in image_names:
        print(name)
        
print(len(image_names))
print(len(available_images))

