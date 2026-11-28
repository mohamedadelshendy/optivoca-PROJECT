import os
import time
from datetime import datetime
import requests

ESP_IP = "10.150.22.161"          # IP الكاميرا من Serial Monitor
SAVE_DIR = r"C:\Users\QS\Desktop\detectmoney\my_photos"        # الفولدر اللي هتتحفظ فيه الصور
os.makedirs(SAVE_DIR, exist_ok=True)

last_id = None
print("Waiting for button presses...")

while True:
    try:
        r = requests.get(f"http://{ESP_IP}/status", timeout=3)
        current_id = r.text.strip()

        if last_id is None:
            last_id = current_id          # نتجاهل الصورة القديمة عند البدء
        elif current_id != last_id:
            img = requests.get(f"http://{ESP_IP}/photo", timeout=10)
            name = datetime.now().strftime("%Y%m%d_%H%M%S") + ".jpg"
            path = os.path.join(SAVE_DIR, name)
            with open(path, "wb") as f:
                f.write(img.content)
            print("Saved:", path)
            last_id = current_id

    except requests.RequestException as e:
        print("Error:", e)

    time.sleep(0.5)