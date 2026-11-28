// Recipe Maker without a screen: for any ESP32-S3 board with PSRAM. Type a main and a
// kind of dish over serial (115200), e.g. "pumpkin soup", and it writes a recipe back as
// it goes. Same model, prompts and sampling as the CoreS3 app.

#include <Arduino.h>
#include "esp_partition.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#define LLM_INT8_ACT 1
#include "llm.h"
#include "vocab.h"
#include "picks.h"

#ifndef MODEL_OFFSET
#define MODEL_OFFSET 0   // where the model starts inside the "model" partition
#endif
static const int N_GENERATE = 240;
static const float TEMPERATURE = 0.7f;
static const int TOP_K = 40;

static Model model;
static Scratch s;

static void *ps(size_t n) {   // PSRAM when there is some, else internal RAM
  void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  return p ? p : malloc(n);
}

static bool load() {
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) { Serial.println("no \"model\" partition: check the partition table"); return false; }
  const void *base;
  esp_partition_mmap_handle_t h;
  if (esp_partition_mmap(part, MODEL_OFFSET, part->size - MODEL_OFFSET, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK ||
      llm_load((const uint8_t *)base, &model) || model.out_vocab != VOCAB_N) {
    Serial.println("no recipe model: pio run -e <this env> -t upload_model");
    return false;
  }
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x = (float *)ps(D * 4); s.h = (float *)ps((F > D ? F : D) * 4); s.qkv = (float *)ps(3 * D * 4);
  s.att = (float *)ps(D * 4); s.g1 = (float *)ps(F * 4); s.g2 = (float *)ps((P > F ? P : F) * 4);
  s.ple = (float *)ps(L * P * 4); s.tmpP = (float *)ps(L * P * 4); s.trow = (float *)ps(L * P * 4);
  s.scores = (float *)ps(S * 4); s.logits = (float *)ps(model.out_vocab * 4);
  s.kcache = (float *)ps((size_t)L * S * D * 4); s.vcache = (float *)ps((size_t)L * S * D * 4);
  if (!s.kcache || !s.vcache) { Serial.println("not enough memory: this needs an ESP32-S3 with PSRAM"); return false; }
  if (llm_stage_core_int8_alloc(&model, ps) != llm_core_stage_count(&model)) { Serial.println("staging failed"); return false; }
  void *head = ps(llm_stage_int8_bytes(&model.out_head));
  if (!head) { Serial.println("staging failed"); return false; }
  llm_stage_int8(&model.out_head, head);
  Serial.printf("recipe model loaded: %d layers, width %d\n", L, D);
  return true;
}

static int sample(const float *logits, int n) {
  static int idx[TOP_K];
  static float val[TOP_K], pr[TOP_K];
  int cnt = 0;
  for (int v = 0; v < n; v++) {
    float x = logits[v];
    if (cnt < TOP_K || x > val[TOP_K - 1]) {
      int i = cnt < TOP_K ? cnt++ : TOP_K - 1;
      while (i > 0 && val[i - 1] < x) { val[i] = val[i - 1]; idx[i] = idx[i - 1]; i--; }
      val[i] = x; idx[i] = v;
    }
  }
  float mx = val[0], sum = 0.f;
  for (int i = 0; i < cnt; i++) { pr[i] = expf((val[i] - mx) / TEMPERATURE); sum += pr[i]; }
  float r = (esp_random() / 4294967296.0f) * sum;
  for (int i = 0; i < cnt; i++) { r -= pr[i]; if (r <= 0.f) return idx[i]; }
  return idx[cnt - 1];
}

static void write_recipe(int m, int d) {
  Serial.printf("\n>>> Main: %s, Dish: %s\n", MAIN_LABEL[m], DISH_LABEL[d]);
  int64_t t0 = esp_timer_get_time();
  int pos = 0, step = 0;
  for (int i = 0; i < PROMPT_LEN[m][d]; i++) llm_forward(&model, PROMPT_IDS[m][d][i], pos++, &s);
  int max_steps = model.c.seq_len - pos < N_GENERATE ? model.c.seq_len - pos : N_GENERATE;
  for (; step < max_steps; step++) {
    int tok = sample(s.logits, model.out_vocab);
    if (tok == EOT_ID) break;
    Serial.write(VOCAB_BLOB + VOCAB_OFF[tok], VOCAB_OFF[tok + 1] - VOCAB_OFF[tok]);
    llm_forward(&model, tok, pos++, &s);
  }
  float secs = (esp_timer_get_time() - t0) / 1e6f;
  Serial.printf("\n--- done: %d tokens in %.1f s, %.2f tok/s ---\n", step, secs, step / secs);
}

static int find(const char *const *labels, int n, const char *word) {
  for (int i = 0; i < n; i++) if (!strcasecmp(labels[i], word)) return i;
  return -1;
}

static bool ready = false;

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Recipe Maker (no screen) ===");
  ready = load();
  if (ready) Serial.println("type a main and a dish, e.g. pumpkin soup");
}

void loop() {
  static char line[64];
  static int len = 0;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch != '\r' && ch != '\n') { if (len < 63) line[len++] = ch; continue; }
    if (!len) continue;
    line[len] = 0;
    len = 0;
    if (!ready) { Serial.println("not ready: see the messages above"); continue; }
    char *sp = strchr(line, ' ');
    if (!sp) { Serial.println("type a main and a dish, e.g. pumpkin soup"); continue; }
    *sp = 0;
    int m = find(MAIN_LABEL, N_MAINS, line), d = find(DISH_LABEL, N_DISHES, sp + 1);
    if (m < 0 || d < 0) { Serial.println("unknown main or dish"); continue; }
    if (!PICK_ENABLED[m][d]) { Serial.println("too few training recipes for that pair"); continue; }
    write_recipe(m, d);
  }
  delay(5);
}
