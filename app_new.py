import os
import cv2
import torch
import numpy as np
from PIL import Image
from flask import Flask, render_template, request
from torchvision import transforms
from model import BiSeNet
from makeup import hair
import random  

PALETTES = {
    0: [  # Cool & Natural
        ["#D9A882", "#A2DADA", "#F68B8B", "#F5E7C3"],
        ["#5D4B40", "#7F9C92", "#C45A5A", "#A7B6B4"],
        ["#B36B3D", "#E4D4B7", "#F08A8A", "#512525"],
    ],
    1: [  # Warm & Bright
        ["#A0522D", "#E1C699", "#E57373", "#FFD580"],  # warm brown hair, light lens, coral lips, soft yellow clothes
        ["#4A403A", "#8DA399", "#B34747", "#9AB9B7"],        
        ["#C7A997", "#ABC0BB", "#EAA3A3", "#691DBB"],
    ],
    2: [  # Soft Pastel
        ["#2A252F", "#5C7A86", "#A32E31", "#3A565A"],
        ["#D1B7AA", "#9DB8B5", "#E5A4A4", "#D0BBDE"],
        ["#8A3500", "#332436", "#D1259A", "#58FFF4"],

    ],
    3: [  # Bold & Dark
        ["#1F1B24", "#4A7E94", "#9E2A2B", "#354F52"],  # jet black hair, steel blue lens, dark red lips, deep teal clothes
        ["#CBB3A5", "#A9C6C2", "#E9A6A6", "#D7C4E0"],  # soft brown hair, pastel green lens, pale pink lips, lavender clothes
        ["#231E28", "#1D282D", "#922F30", "#05A6B1"],
    ],
    4: [  # Autumn Vibes
        ["#7B3F00", "#C49E3F", "#8B4D40", "#C2B280"],  # chestnut hair, amber lens, brick lips, beige clothes
        ["#2A252F", "#5C7A86", "#A32E31", "#3A565A"],
        ["#E46253", "#FFE165", "#FF6A8A", "#FF916F"],
    ],
    5: [  # Fresh & Bright
        ["#D8A47F", "#9FD9D9", "#F08A8A", "#F7E6C4"],  # strawberry blonde, aqua lens, pink lips, cream clothes
        ["#3B2F2F", "#6B8E23", "#C94C4C", "#A8B5BA"],  # dark brown hair, olive lens, muted red lips, grayish clothes
        ["#D6A47D", "#9CD8D8", "#F08989", "#B2924C"],
    ],
    6: [  # Romantic & Soft
        ["#A9746E", "#C7D3D4", "#D87070", "#E9CFCF"],  # dusty rose hair, pale gray lens, rose lips, blush clothes
        ["#2A252F", "#5C7A86", "#A32E31", "#3A565A"],
        ["#E46253", "#FFE165", "#FF6A8A", "#FF916F"],

    ],
    7: [  # Vibrant & Fun
        ["#E26D5A", "#FFE066", "#FF6F91", "#FF9671"],  # bright auburn hair, sunny yellow lens, hot pink lips, coral clothes
        ["#2A252F", "#5C7A86", "#A32E31", "#3A565A"],
        ["#B17B78", "#C9D5D5", "#D97474", "#EBCFCF"],

    ],
}

UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def crop_face(image, scale=1.5):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(faces) == 0:
        return image
    x, y, w, h = max(faces, key=lambda b: b[2]*b[3])
    cx, cy = x + w // 2, y + h // 2
    nw, nh = int(w * scale), int(h * scale)
    x1, y1 = max(cx - nw // 2, 0), max(cy - nh // 2, 0)
    x2, y2 = min(cx + nw // 2, image.shape[1]), min(cy + nh // 2, image.shape[0])
    return image[y1:y2, x1:x2]

def apply_color_mask(base_img, mask, color, alpha=0.5):
    mask_bool = mask == 255
    color_layer = np.zeros_like(base_img)
    color_layer[:, :] = color
    blended = base_img.copy()
    for c in range(3):
        blended[:,:,c] = np.where(mask_bool,
                                  (1-alpha)*base_img[:,:,c] + alpha*color_layer[:,:,c],
                                  base_img[:,:,c])
    return blended.astype(np.uint8)

def approximate_eyeball_from_mask(eye_mask, scale=0.3):
    coords = cv2.findNonZero(eye_mask)
    if coords is None:
        return np.zeros_like(eye_mask)
    mean = np.mean(coords, axis=0)[0]
    center = (int(mean[0]), int(mean[1]))
    x,y,w,h = cv2.boundingRect(coords)
    radius = int(min(w,h)*scale)
    eyeball_mask = np.zeros_like(eye_mask)
    cv2.circle(eyeball_mask, center, radius, 255, -1)
    return eyeball_mask

n_classes = 19
net = BiSeNet(n_classes=n_classes)
net.load_state_dict(torch.load("res/cp/79999_iter.pth", map_location="cpu"))
net.eval()

to_tensor = transforms.Compose([
    transforms.Resize((512,512)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files.get("file")
        if not file or file.filename == "":
            return render_template("makeover.html", error="No file selected")

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        # DEFAULT cluster_num and palette_num for testing,
        # You can change these manually here or from UI parameters
        cluster_num = random.randint(0, 7)  # Change this as needed
        palette_num = 0  # Change this as needed

        return process_image(file.filename, cluster_num, palette_num)

    else:  # GET
        cluster_num = request.args.get("cluster_num", type=int)
        palette_num = request.args.get("palette_num", type=int)
        filename = request.args.get("filename")

        if None in (cluster_num, palette_num, filename):
            return render_template("makeover.html")  # no image yet

        return process_image(filename, cluster_num, palette_num)

def hex_to_bgr(hex_color):
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2],16)
    g = int(hex_color[2:4],16)
    b = int(hex_color[4:6],16)
    return [r,g,b]

def process_image(filename, cluster_num, palette_num):
    cluster_palettes = PALETTES.get(cluster_num)
    if cluster_palettes is None:
        return render_template("makeover.html", error=f"Invalid cluster_num: {cluster_num}")

    if not (0 <= palette_num < len(cluster_palettes)):
        return render_template("makeover.html", error=f"Invalid palette_num: {palette_num}")

    selected_palette = cluster_palettes[palette_num]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    img_bgr = cv2.imread(filepath)
    if img_bgr is None:
        return render_template("makeover.html", error="File not found")

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_cropped = crop_face(img_rgb, scale=1.8)
    img_cropped_bgr = cv2.cvtColor(img_cropped, cv2.COLOR_RGB2BGR)

    cropped_filename = "cropped_" + filename
    cropped_path = os.path.join(app.config["UPLOAD_FOLDER"], cropped_filename)
    cv2.imwrite(cropped_path, img_cropped_bgr)

    img_pil = Image.fromarray(img_cropped)
    img_tensor = to_tensor(img_pil).unsqueeze(0)
    out = net(img_tensor)[0]
    parsing = out.squeeze(0).cpu().detach().numpy().argmax(0)

    height, width = img_cropped.shape[:2]
    parsing_resized = Image.fromarray(parsing.astype(np.uint8)).resize((width,height), Image.NEAREST)
    parsing_resized_np = np.array(parsing_resized)

    hair_color = hex_to_bgr(selected_palette[0])
    lens_color = hex_to_bgr(selected_palette[1])
    lip_color = hex_to_bgr(selected_palette[2])
    cloth_color = hex_to_bgr(selected_palette[3])

    img_makeup = hair(img_cropped, parsing_resized_np, 17, hair_color)

    upper_lip_mask = (parsing_resized_np == 12).astype(np.uint8)*255
    lower_lip_mask = (parsing_resized_np == 13).astype(np.uint8)*255
    cloth_mask = (parsing_resized_np == 16).astype(np.uint8)*255

    img_makeup = apply_color_mask(img_makeup, upper_lip_mask, lip_color, alpha=0.5)
    img_makeup = apply_color_mask(img_makeup, lower_lip_mask, lip_color, alpha=0.5)
    img_makeup = apply_color_mask(img_makeup, cloth_mask, cloth_color, alpha=0.6)

    left_eye_mask = (parsing_resized_np == 4).astype(np.uint8)*255
    right_eye_mask = (parsing_resized_np == 5).astype(np.uint8)*255
    eyeball_left = approximate_eyeball_from_mask(left_eye_mask, scale=0.5)
    eyeball_right = approximate_eyeball_from_mask(right_eye_mask, scale=0.5)

    img_makeup = apply_color_mask(img_makeup, eyeball_left, lens_color, alpha=0.4)
    img_makeup = apply_color_mask(img_makeup, eyeball_right, lens_color, alpha=0.4)

    result_filename = "result_" + filename
    result_path = os.path.join(app.config["RESULT_FOLDER"], result_filename)
    cv2.imwrite(result_path, cv2.cvtColor(img_makeup, cv2.COLOR_RGB2BGR))

    return render_template("makeover.html",
                           original_image=cropped_filename,
                           result_image=result_filename,
                           palettes=PALETTES,
                           selected_cluster=cluster_num,
                           selected_palette=palette_num,
                           filename=filename)

if __name__ == "__main__":
    app.run(debug=True)
