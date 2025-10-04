from PIL import Image

img = Image.open("A2A.png")
width, height = img.size
new_size = (width // 4, height // 4)  # 按比例缩小一半
img_resized = img.resize(new_size, Image.Resampling.LANCZOS)
img_resized.save("resized_A2A.png")