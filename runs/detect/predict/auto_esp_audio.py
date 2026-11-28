import os
import time
import struct
import queue
import threading
import subprocess
import serial
import imageio_ffmpeg
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# ===== الإعدادات =====
COM_PORT     = "COM12"
BAUD_RATE    = 921600
WATCH_FOLDER = r"C:\Users\QS\Desktop\detectmoney\runs\detect\predict"
AUDIO_EXTS   = {".mp3", ".wav", ".m4a", ".ogg", ".flac"}
UPLOAD_CHUNK = 4096
FFMPEG       = imageio_ffmpeg.get_ffmpeg_exe()

os.makedirs(WATCH_FOLDER, exist_ok=True)

jobs   = queue.Queue()
recent = {}          # لمنع تكرار نفس الملف
lock   = threading.Lock()


def open_serial():
    ser = serial.Serial()
    ser.port = COM_PORT
    ser.baudrate = BAUD_RATE
    ser.timeout = 3
    ser.dtr = False        # عشان ما يحصلش reset للـ ESP32
    ser.rts = False
    ser.open()
    return ser


def wait_stable(path, timeout=15):
    """ينتظر لحد ما الملف يخلص كتابة (الحجم ثابت)."""
    start = time.time()
    last = -1
    while time.time() - start < timeout:
        try:
            size = os.path.getsize(path)
            if size > 0 and size == last:
                with open(path, "rb"):
                    pass
                return True
            last = size
        except OSError:
            pass
        time.sleep(0.3)
    return False


def to_pcm(path):
    """تحويل الملف لـ PCM خام 44100Hz ستيريو 16bit في الذاكرة."""
    cmd = [FFMPEG, "-v", "error", "-i", path,
           "-f", "s16le", "-ar", "44100", "-ac", "2", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 or not r.stdout:
        raise RuntimeError(r.stderr.decode(errors="ignore").strip() or "فشل FFmpeg")
    return r.stdout


def wait_for(ser, prefixes, timeout):
    """يقرأ سطور لحد ما يلاقي واحدة بتبدأ بأي prefix."""
    end = time.time() + timeout
    while time.time() < end:
        line = ser.readline().decode(errors="ignore").strip()
        if line and any(line.startswith(p) for p in prefixes):
            return line
    return None


def upload(ser, data):
    ser.reset_input_buffer()
    ser.write(b"UPLOAD" + struct.pack("<I", len(data)))

    line = wait_for(ser, ("READY", "ERR"), 3)
    if line != "READY":
        raise RuntimeError(f"ESP32 رفض الرفع: {line or 'لا يوجد رد'}")

    for i in range(0, len(data), UPLOAD_CHUNK):
        ser.write(data[i:i + UPLOAD_CHUNK])
        ack = ser.read(1)
        if ack != b"K":
            raise RuntimeError("انقطع التزامن أثناء الرفع")

    line = wait_for(ser, ("DONE", "ERR"), 5)
    if line != "DONE":
        raise RuntimeError(f"فشل الحفظ على ESP32: {line or 'انتهت المهلة'}")


def worker(ser):
    while True:
        path = jobs.get()
        name = os.path.basename(path)
        try:
            if not wait_stable(path):
                print(f"[!] الملف غير جاهز: {name}")
                continue
            print(f"[+] تحويل ورفع: {name}")
            data = to_pcm(path)
            print(f"    الحجم: {len(data) / 1024 / 1024:.2f} MB")
            upload(ser, data)
            print("[✓] تم الرفع والتشغيل تلقائيًا")
        except Exception as e:
            print(f"[!] خطأ: {e}")
        finally:
            jobs.task_done()


def queue_file(path):
    name = os.path.basename(path)
    ext = os.path.splitext(name)[1].lower()
    if ext not in AUDIO_EXTS or "temp" in name.lower():
        return
    now = time.time()
    with lock:
        if now - recent.get(path, 0) < 3:
            return
        recent[path] = now
    jobs.put(path)


class Handler(FileSystemEventHandler):
    def on_created(self, event):
        if not event.is_directory:
            queue_file(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            queue_file(event.dest_path)


if __name__ == "__main__":
    ser = open_serial()
    threading.Thread(target=worker, args=(ser,), daemon=True).start()

    observer = Observer()
    observer.schedule(Handler(), WATCH_FOLDER, recursive=False)
    observer.start()

    print(f"=== مراقبة المجلد: {WATCH_FOLDER} ===")
    print("أي ملف صوت جديد هيترفع تلقائيًا ويشتغل على السماعة.")
    print("اضغط الزرار للإيقاف/التشغيل.\n")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
        ser.close()
    observer.join()