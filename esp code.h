#include <Arduino.h>
#include <LittleFS.h>
#include "BluetoothA2DPSource.h"
#include "freertos/ringbuf.h"
#include "esp_bt.h"

// ===== الإعدادات =====
static esp_bd_addr_t SPEAKER_MAC = {0x24, 0xDF, 0x17, 0x28, 0x50, 0xE2};
static const int    BUTTON_PIN   = 4;
static const char*  AUDIO_PATH   = "/sound.pcm";
static const char*  TMP_PATH     = "/sound.tmp";
static const size_t RING_SIZE    = 32768;
static const size_t FEED_CHUNK   = 2048;   // لازم يكون مضاعف 4 (ستيريو 16bit)
static const size_t UPLOAD_CHUNK = 4096;

// ===== الحالة =====
BluetoothA2DPSource a2dp;
RingbufHandle_t     rb = nullptr;
File                audioFile;
volatile bool       playing   = false;
volatile bool       uploading = false;
static uint8_t      feedBuf[FEED_CHUNK];
static uint8_t      uploadBuf[UPLOAD_CHUNK];

// ===== callback الـ A2DP (بيشتغل في تاسك البلوتوث) =====
int32_t getAudioData(Frame* frame, int32_t frameCount) {
  size_t need = frameCount * sizeof(Frame);
  uint8_t* out = (uint8_t*)frame;
  size_t off = 0;

  if (playing && rb) {
    while (off < need) {
      size_t sz = 0;
      void* p = xRingbufferReceiveUpTo(rb, &sz, 0, need - off);
      if (!p) break;
      memcpy(out + off, p, sz);
      vRingbufferReturnItem(rb, p);
      off += sz;
    }
  }
  if (off < need) memset(out + off, 0, need - off);   // صمت لو مفيش داتا أو متوقف
  return frameCount;
}

void connectionStateChanged(esp_a2d_connection_state_t state, void*) {
  if (uploading) return;   // ما نطبعش وسط الرفع عشان ما نخربش البروتوكول
  if (state == ESP_A2D_CONNECTION_STATE_CONNECTED)    Serial.println("[BT] متصل");
  if (state == ESP_A2D_CONNECTION_STATE_DISCONNECTED) Serial.println("[BT] غير متصل");
}

// ===== تفريغ الـ ring buffer =====
void drainRing() {
  size_t sz;
  void* p;
  while ((p = xRingbufferReceiveUpTo(rb, &sz, 0, RING_SIZE)) != nullptr) {
    vRingbufferReturnItem(rb, p);
  }
}

// ===== تغذية الـ ring buffer من الملف (داخل الـ loop) =====
void feedRing() {
  if (!playing || !audioFile) return;
  if (xRingbufferGetCurFreeSize(rb) < FEED_CHUNK + 64) return;

  int n = audioFile.read(feedBuf, FEED_CHUNK);
  if (n <= 0) {                       // خلص الملف → ارجع للأول (لوب)
    audioFile.seek(0);
    return;
  }
  if (xRingbufferSend(rb, feedBuf, n, 0) != pdTRUE) {
    audioFile.seek(audioFile.position() - n);   // ما اتبعتش → ارجع خطوة
  }
}

// ===== تشغيل / إيقاف =====
void togglePlay() {
  if (!audioFile) {
    Serial.println("!! لا يوجد صوت محفوظ");
    return;
  }
  playing = !playing;
  Serial.println(playing ? ">> تشغيل" : "|| إيقاف");
}

// ===== الزرار (debounce بالبرمجة) =====
void handleButton() {
  static bool     stableState = HIGH;
  static bool     lastRead    = HIGH;
  static uint32_t lastChange  = 0;

  bool r = digitalRead(BUTTON_PIN);
  if (r != lastRead) {
    lastRead = r;
    lastChange = millis();
  } else if (r != stableState && millis() - lastChange >= 30) {
    stableState = r;
    if (stableState == LOW) togglePlay();   // الضغط = LOW
  }
}

// ===== استقبال ملف جديد =====
void failUpload(const char* code, File& f) {
  f.close();
  LittleFS.remove(TMP_PATH);
  while (Serial.available()) Serial.read();
  Serial.println(code);
  uploading = false;
}

void receiveUpload() {
  uploading = true;
  playing = false;
  if (audioFile) audioFile.close();

  uint32_t size = 0;
  if (Serial.readBytes((char*)&size, 4) != 4 || size == 0) {
    while (Serial.available()) Serial.read();
    Serial.println("ERR_SIZE");
    uploading = false;
    return;
  }

  // التأكد من المساحة (القديم بيتحسب كمان لأنه هيتستبدل)
  size_t oldSize = 0;
  if (LittleFS.exists(AUDIO_PATH)) {
    File old = LittleFS.open(AUDIO_PATH, "r");
    oldSize = old.size();
    old.close();
  }
  size_t avail = LittleFS.totalBytes() - LittleFS.usedBytes() + oldSize;
  if (size + 8192 > avail) {
    while (Serial.available()) Serial.read();
    Serial.println("ERR_SIZE");
    uploading = false;
    return;
  }

  if (LittleFS.exists(TMP_PATH)) LittleFS.remove(TMP_PATH);
  File f = LittleFS.open(TMP_PATH, FILE_WRITE);
  if (!f) {
    Serial.println("ERR_FS");
    uploading = false;
    return;
  }

  Serial.println("READY");

  uint32_t got = 0;
  while (got < size) {
    size_t want = min((uint32_t)UPLOAD_CHUNK, size - got);
    size_t r = Serial.readBytes((char*)uploadBuf, want);
    if (r != want) { failUpload("ERR_TIMEOUT", f); return; }
    f.write(uploadBuf, r);
    got += r;
    Serial.write('K');
  }
  f.close();

  // استبدال آمن: القديم يتمسح بعد ما الجديد يكون اتكتب كامل
  LittleFS.remove(AUDIO_PATH);
  LittleFS.rename(TMP_PATH, AUDIO_PATH);

  audioFile = LittleFS.open(AUDIO_PATH, "r");
  drainRing();
  Serial.println("DONE");

  uploading = false;
  playing = true;     // يشتغل تلقائيًا بعد الرفع
}

// ===== قراءة أمر الرفع من السيريال (نافذة منزلقة عشان نتجنب أي تخمين) =====
void checkSerial() {
  static char win[6] = {0};
  while (Serial.available()) {
    memmove(win, win + 1, 5);
    win[5] = Serial.read();
    if (memcmp(win, "UPLOAD", 6) == 0) {
      memset(win, 0, sizeof(win));
      receiveUpload();
      return;
    }
  }
}

void setup() {
  Serial.setRxBufferSize(8192);
  Serial.begin(921600);
  Serial.setTimeout(3000);

  pinMode(BUTTON_PIN, INPUT_PULLUP);

  if (!LittleFS.begin(true)) {
    Serial.println("!! فشل LittleFS");
    while (true) delay(1000);
  }

  rb = xRingbufferCreate(RING_SIZE, RINGBUF_TYPE_BYTEBUF);
  if (LittleFS.exists(AUDIO_PATH)) audioFile = LittleFS.open(AUDIO_PATH, "r");

  a2dp.set_on_connection_state_changed(connectionStateChanged);
  a2dp.set_ssp_enabled(true);
  a2dp.set_auto_reconnect(true);
  a2dp.set_volume(45);
  a2dp.start(getAudioData);
  esp_bredr_tx_power_set(ESP_PWR_LVL_P3, ESP_PWR_LVL_P6);

  a2dp.connect_to(SPEAKER_MAC);
}

void loop() {
  static uint32_t lastTry = 0;

  checkSerial();
  handleButton();

  for (int i = 0; i < 4; i++) feedRing();

  if (!a2dp.is_connected() && millis() - lastTry > 5000) {
    lastTry = millis();
    a2dp.connect_to(SPEAKER_MAC);
  }

  delay(1);
}