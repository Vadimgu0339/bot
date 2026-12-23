from PIL import Image

img = Image.open("raw_frame.png").convert("RGB")
sx, sy = img.width / 720, img.height / 1280
l, t, r, b = 380, 1121, 565, 1194
img.crop((int(l*sx), int(t*sy), int(r*sx), int(b*sy))).save(
    "clashroyalebuildabot/images/screen/end_of_game_new.jpg")