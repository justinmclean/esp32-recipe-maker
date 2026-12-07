// Recipe Maker: pick a main ingredient and a kind of dish on the touchscreen, and a
// small model trained on about 200,000 recipes (RecipeNLG, converted to Australian style)
// writes a recipe on the CoreS3.
//
// The inference code (llm.h, llm_s3.h, llm_s3_dot.S) comes from justinmclean/esp32-ai, a
// fork of slvDev/esp32-ai (MIT). The UI is based on Story Maker in esp-workshop.
//
// Memory placement:
//   flash   PLE table + token embedding, memory-mapped from the "model" partition
//   PSRAM   repacked 4-bit weights (those that don't fit internal RAM), quantised
//           attention cache, logits, recipe canvas
//   SRAM    scratch, norm vectors, and as many repacked weights as fit

#include <M5Unified.h>
#include "esp_partition.h"
#include "model_dir.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"

#define LLM_INT8_ACT 1
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "vocab.h"
#include "picks.h"

// ---- tunables --------------------------------------------------------------
static const int   N_GENERATE  = 240;   // max tokens per recipe
static const float TEMPERATURE = 0.7f;  // pick test: main in list 92%, method strays 5%, repeats 5%
static const int   TOP_K       = 40;
// Internal RAM left for the app after the fastest weights move there from PSRAM.
static const size_t SRAM_RESERVE = 48 * 1024;

// ---- model state -----------------------------------------------------------
static Model model;
static Scratch s;

static void *ps(size_t n) { return heap_caps_malloc(n, MALLOC_CAP_SPIRAM); }
static void fatal(const char *msg) {
  Serial.printf("FATAL: %s\n", msg);
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setTextColor(TFT_RED, TFT_BLACK);
  M5.Display.setTextDatum(top_left);
  M5.Display.setFont(&fonts::Font0);
  M5.Display.setTextSize(2);
  M5.Display.setCursor(4, 40);
  M5.Display.printf("FATAL: %s", msg);
  while (1) delay(1000);
}
static void *ps_or_die(size_t n, const char *what) {
  void *p = ps(n);
  if (!p) fatal(what);
  return p;
}
static void *sram_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) fatal(what);
  return p;
}

static void copy_norms_to_sram() {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim;
  const float **vecs[3 * 32 + 2];
  int sizes[3 * 32 + 2], n_vec = 0;
  vecs[n_vec] = &model.ple_proj_norm; sizes[n_vec++] = P;
  for (int l = 0; l < L; l++) {
    vecs[n_vec] = &model.attn_norm[l]; sizes[n_vec++] = D;
    vecs[n_vec] = &model.ffn_norm[l];  sizes[n_vec++] = D;
    vecs[n_vec] = &model.ple_norm[l];  sizes[n_vec++] = D;
  }
  vecs[n_vec] = &model.out_norm; sizes[n_vec++] = D;
  for (int i = 0; i < n_vec; i++) {
    size_t bytes = (size_t)sizes[i] * sizeof(float);
    void *dst = sram_or_die(bytes, "norm vector");
    memcpy(dst, *vecs[i], bytes);
    *vecs[i] = (const float *)dst;
  }
}

static void alloc_scratch() {
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x      = (float *)sram_or_die(D * 4, "x");
  s.h      = (float *)sram_or_die((F > D ? F : D) * 4, "h");
  s.qkv    = (float *)sram_or_die(3 * D * 4, "qkv");
  s.att    = (float *)sram_or_die(D * 4, "att");
  s.g1     = (float *)sram_or_die(F * 4, "g1");
  s.g2     = (float *)sram_or_die((P > F ? P : F) * 4, "g2");
  s.ple    = (float *)sram_or_die(L * P * 4, "ple");
  s.tmpP   = (float *)sram_or_die(L * P * 4, "tmpP");
  s.trow   = (float *)sram_or_die(L * P * 4, "trow");
  s.scores = (float *)sram_or_die(S * 4, "scores");
  s.logits = (float *)ps_or_die((size_t)model.out_vocab * 4, "logits");
  // The attention cache in 8-bit keys and 16-bit values (LLM_KV_QUANT), in place of floats.
  llm_kv_quant_bind(&model, &s, ps_or_die(llm_kv_main_bytes(&model), "kv cache"),
                    ps_or_die(llm_kv_key_bytes(&model), "kv keys"),
                    sram_or_die(llm_kv_hot_bytes(&model), "kv temporaries"));
}

static void load_model() {
  const esp_partition_t *part = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) fatal("model partition not found (pio run -t upload_model)");
  const void *base;
  esp_partition_mmap_handle_t h;
  size_t off = model_dir_find(part, "recipe", 0);   // the lookup table, else the partition's start
  if (esp_partition_mmap(part, off, part->size - off, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK)
    fatal("mmap failed");
  if (llm_load((const uint8_t *)base, &model))
    fatal("bad model magic (pio run -t upload_model)");
  // The TinyStories model uses a 32,768 vocabulary: catch a model that was not reflashed.
  if (VOCAB_N != model.out_vocab) fatal("not the recipe model: pio run -t upload_model");

  alloc_scratch();
  copy_norms_to_sram();
  // The S3's vector instructions on both cores, with as many weights in internal RAM as
  // leaves SRAM_RESERVE. If this fails, the portable code still runs, more slowly.
  size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  int n = llm_s3_init(&model, NULL, 1, free_sram > SRAM_RESERVE ? free_sram - SRAM_RESERVE : 0);
  Serial.printf("model loaded: D=%d L=%d vocab=%d, PSRAM used %.2f MB, llm_s3_init %d, "
                "%u KB of weights in internal RAM, %u KB internal RAM free\n",
                model.c.dim, model.c.n_layers, model.out_vocab,
                (heap_caps_get_total_size(MALLOC_CAP_SPIRAM) - heap_caps_get_free_size(MALLOC_CAP_SPIRAM)) / 1048576.0, n,
                (unsigned)(llm_s3_sram_used / 1024),
                (unsigned)(heap_caps_get_free_size(MALLOC_CAP_INTERNAL) / 1024));
}

static inline const unsigned char *tokBytes(int id) { return VOCAB_BLOB + VOCAB_OFF[id]; }
static inline int tokLen(int id) { return VOCAB_OFF[id + 1] - VOCAB_OFF[id]; }

// ---- display basics --------------------------------------------------------
static const int BAR_H = 24;
static const int BTN_STRIP = 44;   // Again / New buttons under a finished recipe
static int screenW, screenH;

static void drawBar(const char *msg, uint16_t bg = TFT_NAVY, const char *right = "") {
  M5.Display.fillRect(0, 0, screenW, BAR_H, bg);
  M5.Display.setTextColor(TFT_WHITE, bg);
  M5.Display.setTextSize(1);
  M5.Display.setFont(&fonts::FreeSansBold9pt7b);
  if (M5.Display.textWidth(msg) + M5.Display.textWidth(right) > screenW - 24)
    M5.Display.setFont(&fonts::Font2);
  // Still too long: the message matters more than the right-hand note.
  if (M5.Display.textWidth(msg) + M5.Display.textWidth(right) > screenW - 24) right = "";
  M5.Display.setTextDatum(middle_left);
  M5.Display.drawString(msg, 6, BAR_H / 2);
  M5.Display.setTextDatum(middle_right);
  M5.Display.drawString(right, screenW - 6, BAR_H / 2);
}

static const lgfx::IFont *const BUTTON_FONTS[] = { &fonts::FreeSansBold12pt7b, &fonts::FreeSansBold9pt7b,
                                                    &fonts::Font2 };

// The largest button font (index into BUTTON_FONTS) at which every label fits width w,
// so a grid of buttons shares one size.
static int buttonFont(int w, const char *const *labels, int n) {
  M5.Display.setTextSize(1);
  int i = 0;
  for (; i < 2; i++) {
    M5.Display.setFont(BUTTON_FONTS[i]);
    bool fits = true;
    for (int k = 0; k < n; k++) fits = fits && M5.Display.textWidth(labels[k]) <= w - 10;
    if (fits) break;
  }
  return i;
}

// minFont: start from this size, so a row or grid of buttons can share one size.
static void drawButton(int x, int y, int w, int h, const char *label, uint16_t fill, uint16_t text,
                       int minFont = 0) {
  M5.Display.fillRoundRect(x, y, w, h, 8, fill);
  M5.Display.setTextColor(text, fill);
  M5.Display.setTextDatum(middle_center);
  M5.Display.setTextSize(1);
  for (int i = minFont; i < 3; i++) {
    M5.Display.setFont(BUTTON_FONTS[i]);
    if (M5.Display.textWidth(label) <= w - 10) break;
  }
  M5.Display.drawString(label, x + w / 2, y + h / 2);
}

// ---- pickers -----------------------------------------------------------------
// A grid under the bar, two columns so the longest names fit. Mains: 2 x 7 (14).
// Dishes: 2 x 7 (12 kinds of dish and Back).
struct Grid { int cols, rows, count; };
static const Grid MAIN_GRID = { 2, 7, N_MAINS };
static const Grid DISH_GRID = { 2, 7, N_DISHES + 1 };
static const uint16_t OFF_FILL = 0x2104, OFF_TEXT = 0x6B4D;   // dark grey, mid grey

static void cellRect(const Grid &g, int i, int &x, int &y, int &w, int &h) {
  const int pad = 5;
  w = (screenW - pad * (g.cols + 1)) / g.cols;
  h = (screenH - BAR_H - pad * (g.rows + 1)) / g.rows;
  x = pad + (i % g.cols) * (w + pad);
  y = BAR_H + pad + (i / g.cols) * (h + pad);
}

static int hitCell(const Grid &g, int tx, int ty) {
  for (int i = 0; i < g.count; i++) {
    int x, y, w, h;
    cellRect(g, i, x, y, w, h);
    if (tx >= x && tx < x + w && ty >= y && ty < y + h) return i;
  }
  return -1;
}

static bool mainHasAny(int m) {
  for (int d = 0; d < N_DISHES; d++) if (PICK_ENABLED[m][d]) return true;
  return false;
}

static void drawMainPicker() {
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("Pick the main ingredient");
  int x, y, w, h;
  cellRect(MAIN_GRID, 0, x, y, w, h);
  int f = buttonFont(w, MAIN_LABEL, N_MAINS);
  for (int i = 0; i < N_MAINS; i++) {
    cellRect(MAIN_GRID, i, x, y, w, h);
    bool on = mainHasAny(i);
    drawButton(x, y, w, h, MAIN_LABEL[i], on ? TFT_DARKGREEN : OFF_FILL, on ? TFT_WHITE : OFF_TEXT, f);
  }
}

static void drawDishPicker(int m) {
  M5.Display.fillScreen(TFT_BLACK);
  char t[48];
  snprintf(t, sizeof t, "%s: what kind of dish?", MAIN_LABEL[m]);
  drawBar(t);
  int x, y, w, h;
  cellRect(DISH_GRID, 0, x, y, w, h);
  int f = buttonFont(w, DISH_LABEL, N_DISHES);
  for (int i = 0; i < N_DISHES; i++) {
    cellRect(DISH_GRID, i, x, y, w, h);
    bool on = PICK_ENABLED[m][i];
    drawButton(x, y, w, h, DISH_LABEL[i], on ? TFT_MAROON : OFF_FILL, on ? TFT_WHITE : OFF_TEXT, f);
  }
  cellRect(DISH_GRID, N_DISHES, x, y, w, h);
  drawButton(x, y, w, h, "Back", TFT_DARKGREY, TFT_WHITE, f);
}

// ---- recipe view -------------------------------------------------------------
// The recipe is drawn into a tall canvas in PSRAM. While it is written the view
// follows the newest line; once it is finished it can be dragged to scroll.
static const int CANVAS_H = 1400;
static M5Canvas page(&M5.Display);
static char cur[600];        // the line being written
static int  curLen = 0;
static int  lineY = 0;       // top of the current line in the canvas
static int  lineNo = 0;      // 0 is the title
static int  contentH = 0;    // bottom of everything drawn so far
static int  viewY = 0;       // canvas row shown at the top of the view
static bool section = false; // inside Ingredients or Method (after the title)

static int viewH(bool buttons) { return screenH - BAR_H - (buttons ? BTN_STRIP : 0); }

static bool follow = true;   // while writing, keep the newest line in view

// What the screen already shows, so a token that doesn't scroll the view sends only the
// rows it changed (usually one line of text) rather than the whole view.
static int  shownViewY = -1;               // viewY of the last push; -1: send everything
static bool shownBar = false;              // that push left room for the scroll bar
static int  dirtyTop = CANVAS_H, dirtyBot = 0;   // canvas rows changed since then
static int  drawnBot = 0;                  // bottom of what is drawn in the canvas

static void markDirty(int top, int bot) {
  if (top < dirtyTop) dirtyTop = top;
  if (bot > dirtyBot) dirtyBot = bot;
}

static void pushView(bool buttons) {
  int vh = viewH(buttons);
  int maxY = contentH - vh;
  if (viewY > maxY) viewY = maxY;
  if (viewY < 0) viewY = 0;
  // Scroll bar on the right edge when the recipe is taller than the view. The page
  // never covers the bar's strip (text stops 6 px from the edge), and the strip is
  // painted around the bar rather than cleared first, so the bar does not flicker
  // as each token is drawn.
  bool bar = contentH > vh;
  int a = viewY, b = viewY + vh;           // canvas rows to send
  if (!buttons && viewY == shownViewY && bar == shownBar) {
    if (dirtyTop > a) a = dirtyTop;
    if (dirtyBot < b) b = dirtyBot;
  }
  M5.Display.startWrite();
  if (b > a) {
    M5.Display.setClipRect(0, BAR_H + a - viewY, bar ? screenW - 4 : screenW, b - a);
    page.pushSprite(0, BAR_H - viewY);
    M5.Display.clearClipRect();
  }
  shownViewY = buttons ? -1 : viewY;
  shownBar = bar;
  dirtyTop = CANVAS_H; dirtyBot = 0;
  if (bar) {
    int barH = vh * vh / contentH;
    if (barH < 16) barH = 16;
    int barY = BAR_H + (vh - barH) * viewY / (contentH - vh);
    int x = screenW - 4;
    M5.Display.fillRect(x, BAR_H, 4, barY - BAR_H, TFT_BLACK);
    M5.Display.fillRect(x, barY + barH, 4, BAR_H + vh - (barY + barH), TFT_BLACK);
    M5.Display.fillRect(x, barY, 4, barH, TFT_DARKGREY);   // square: every pixel repainted
  }
  M5.Display.endWrite();
}

// Swipe to scroll. Returns true if this update moved a finger on the recipe.
// M5Unified calls a move a "drag" only after the finger has held still for about
// half a second; a normal swipe is a "flick", so both have to scroll.
static bool dragScroll(const m5::touch_detail_t &t, bool buttons) {
  if (!(t.isFlicking() || t.isDragging()) || t.base_y >= BAR_H + viewH(buttons)) return false;
  int dy = t.deltaY();
  if (dy) { viewY -= dy; pushView(buttons); }
  return true;
}

// Style for a line, chosen from what it starts with.
static void lineStyle(const char *text, const lgfx::IFont *&font, uint16_t &colour) {
  if (lineNo == 0) { font = &fonts::FreeSansBold12pt7b; colour = TFT_YELLOW; return; }
  if (!strncmp(text, "Ingredients:", 12) || !strncmp(text, "Method:", 7)) {
    font = &fonts::FreeSansBold9pt7b; colour = TFT_CYAN; return;
  }
  font = &fonts::Font2; colour = TFT_WHITE;
}

// Draw one recipe line with word wrap at y. Returns the height it takes.
static int drawLine(const char *text, int y) {
  const lgfx::IFont *font;
  uint16_t colour;
  lineStyle(text, font, colour);
  page.setFont(font);
  page.setTextColor(colour, TFT_BLACK);
  page.setTextDatum(top_left);
  const int left = 6, width = screenW - 12;
  const int lh = page.fontHeight() + 2;
  // Continuation rows of a list item or step are indented under its text.
  int indent = 0;
  if (text[0] == '-' && text[1] == ' ') indent = page.textWidth("- ");
  else if (isdigit((unsigned char)text[0])) {
    const char *dot = strchr(text, '.');
    if (dot && dot - text < 3) indent = page.textWidth("10. ");
  }
  int rowY = y, x = 0;
  const char *p = text;
  char word[128];
  while (*p) {
    int n = 0;
    while (*p == ' ' && n < 127) word[n++] = *p++;
    while (*p && *p != ' ' && n < 127) word[n++] = *p++;
    word[n] = 0;
    int w = page.textWidth(word);
    if (x > 0 && x + w > width) {
      rowY += lh;
      x = indent;
      char *q = word;
      while (*q == ' ') q++;
      memmove(word, q, strlen(q) + 1);
      w = page.textWidth(word);
    }
    page.drawString(word, left + x, rowY);
    x += w;
  }
  return rowY - y + lh;
}

static void redrawCurrentLine() {
  // Below the current line the canvas is already black: clear only what it drew last time.
  int oldBot = drawnBot > lineY ? drawnBot : lineY;
  page.fillRect(0, lineY, screenW, oldBot - lineY, TFT_BLACK);
  markDirty(lineY, oldBot);
  drawnBot = lineY;
  cur[curLen] = 0;
  int h = drawLine(cur, lineY);
  contentH = lineY + h;
  drawnBot = contentH;
  markDirty(lineY, contentH);
}

static void newRecipeView() {
  page.fillScreen(TFT_BLACK);
  shownViewY = -1; drawnBot = 0;
  curLen = 0; lineY = 4; lineNo = 0; contentH = 0; viewY = 0; section = false;
  follow = true;
  M5.Display.fillRect(0, BAR_H, screenW, screenH - BAR_H, TFT_BLACK);
}

// Add a generated token to the recipe view. The model's text is shown as written.
static void emitText(const unsigned char *bytes, int len) {
  for (int i = 0; i < len; i++) {
    char c = (char)bytes[i];
    if (c == '\n') {
      redrawCurrentLine();
      lineY = contentH + (lineNo == 0 ? 6 : 0);
      if (!strncmp(cur, "Ingredients:", 12) || !strncmp(cur, "Method:", 7)) section = true;
      lineNo++;
      curLen = 0;
    } else if (c >= 32 && c < 127 && curLen < (int)sizeof cur - 1) {
      if (curLen == 0 && c == ' ') continue;   // the space after "Title:"
      cur[curLen++] = c;
    }
  }
  redrawCurrentLine();
  if (contentH > CANVAS_H - 60) contentH = CANVAS_H - 60;
  if (follow) viewY = contentH - viewH(false);
  pushView(false);
}

static void drawDoneButtons() {
  int y = screenH - BTN_STRIP + 4, h = BTN_STRIP - 8, w = (screenW - 18) / 2;
  M5.Display.fillRect(0, screenH - BTN_STRIP, screenW, BTN_STRIP, TFT_BLACK);
  drawButton(6, y, w, h, "Again", TFT_MAROON, TFT_WHITE);
  drawButton(12 + w, y, w, h, "New", TFT_DARKGREEN, TFT_WHITE);
}

static int hitDoneButton(int tx, int ty) {
  if (ty < screenH - BTN_STRIP) return -1;
  return tx < screenW / 2 ? 0 : 1;
}

// ---- sampling --------------------------------------------------------------
static int sample(const float *logits, int n) {
  return llm_sample_top_k(logits, n, TOP_K, TEMPERATURE, esp_random() / 4294967296.0f);
}

// ---- app state machine -----------------------------------------------------
enum State { PICK_MAIN, PICK_DISH, WRITING, DONE };
static State state = PICK_MAIN;
static int pickMain = 0, pickDish = 0;
static int pos = 0, step = 0, maxSteps = 0;
static int64_t t_start = 0;
static char title[48];

static void showMainPicker() { state = PICK_MAIN; drawMainPicker(); }
static void showDishPicker() { state = PICK_DISH; drawDishPicker(pickMain); }

static void startRecipe(int m, int d) {
  pickMain = m; pickDish = d;
  snprintf(title, sizeof title, "%s %s", MAIN_LABEL[m], DISH_LABEL[d]);
  drawBar("thinking...");
  newRecipeView();
  Serial.printf("\n>>> Main: %s, Dish: %s\n", MAIN_LABEL[m], DISH_LABEL[d]);
  pos = 0; step = 0;
  // Prompt tokens before the last skip the output head: nothing reads their scores.
  for (int i = 0; i < PROMPT_LEN[m][d]; i++)
    llm_forward_prompt(&model, PROMPT_IDS[m][d][i], pos++, &s, i == PROMPT_LEN[m][d] - 1);
  maxSteps = model.c.seq_len - pos;
  if (maxSteps > N_GENERATE) maxSteps = N_GENERATE;
  t_start = esp_timer_get_time();
  state = WRITING;
}

static void finishRecipe(bool stopped) {
  float secs = (esp_timer_get_time() - t_start) / 1e6f;
  float toks = step / secs;
  Serial.printf("\n--- %s: %d tokens in %.1f s, %.2f tok/s ---\n",
                stopped ? "stopped" : "done", step, secs, toks);
  char buf[24];
  snprintf(buf, sizeof buf, "%.1f tok/s", toks);
  drawBar("Made by AI: check times", TFT_DARKGREY, buf);
  drawDoneButtons();
  viewY = 0;            // back to the title
  pushView(true);
  state = DONE;
}

static void stepRecipe() {
  int tok = sample(s.logits, model.out_vocab);
  if (tok == EOT_ID) { finishRecipe(false); return; }
  const unsigned char *b = tokBytes(tok);
  int len = tokLen(tok);
  if ((int)Serial.availableForWrite() >= len) Serial.write(b, len);
  step++;
  emitText(b, len);
  llm_forward(&model, tok, pos++, &s);
  if ((step & 7) == 0) {
    char buf[24];
    snprintf(buf, sizeof buf, "%.1f tok/s", step * 1e6f / (esp_timer_get_time() - t_start));
    drawBar(title, TFT_NAVY, buf);
  }
  if (step >= maxSteps) finishRecipe(true);
}

// ---- serial: "pumpkin soup", "pumpkin", "again", "new", "shot" ----------------------
// "shot" sends the screen as raw RGB565 rows (tools/screenshot.py makes a PNG).
static void screenshot() {
  static uint16_t row[320];
  Serial.printf("SHOT %d %d\n", screenW, screenH);
  for (int y = 0; y < screenH; y++) {
    M5.Display.readRect(0, y, screenW, 1, row);
    Serial.write((const uint8_t *)row, screenW * 2);
  }
  Serial.flush();
}

static bool readSerialLine(char *buf, int cap) {
  static int len = 0;
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\r' || c == '\n') {
      if (len == 0) continue;
      buf[len] = 0; len = 0;
      return true;
    }
    if (len < cap - 1) buf[len++] = c;
  }
  return false;
}

static int findLabel(const char *const *labels, int n, const char *word) {
  for (int i = 0; i < n; i++) if (!strcasecmp(labels[i], word)) return i;
  return -1;
}

static void serialCommand(char *line) {
  if (!strcasecmp(line, "again")) { if (state == DONE) startRecipe(pickMain, pickDish); return; }
  if (!strcasecmp(line, "new")) { showMainPicker(); return; }
  if (!strcasecmp(line, "shot")) { screenshot(); return; }
  char *sp = strchr(line, ' ');
  if (!sp) {
    int m = findLabel(MAIN_LABEL, N_MAINS, line);   // a main alone: show its dishes
    if (m >= 0 && state != WRITING) { pickMain = m; showDishPicker(); return; }
    Serial.println("type a main and a dish, e.g. pumpkin soup");
    return;
  }
  *sp = 0;
  int m = findLabel(MAIN_LABEL, N_MAINS, line), d = findLabel(DISH_LABEL, N_DISHES, sp + 1);
  if (m < 0 || d < 0) { Serial.println("unknown main or dish"); return; }
  if (!PICK_ENABLED[m][d]) { Serial.println("that pair is greyed out (too few recipes)"); return; }
  if (state == WRITING) finishRecipe(true);
  startRecipe(m, d);
}

// ---- setup / loop ------------------------------------------------------------
void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.begin(115200);
  M5.Display.setRotation(1);
  screenW = M5.Display.width();
  screenH = M5.Display.height();
  M5.Display.fillScreen(TFT_BLACK);
  drawBar("loading model...");
  Serial.println("\n=== Recipe Maker ===");

  load_model();
  page.setPsram(true);
  page.setColorDepth(8);
  if (!page.createSprite(screenW, CANVAS_H)) fatal("recipe canvas");
  Serial.println("ready: tap a main and a dish, or type e.g. \"pumpkin soup\"");
  showMainPicker();
}

void loop() {
  M5.update();
  auto t = M5.Touch.getDetail();

  static char line[64];
  if (readSerialLine(line, sizeof line)) { serialCommand(line); return; }

  switch (state) {
    case PICK_MAIN:
      if (t.wasClicked()) {
        int b = hitCell(MAIN_GRID, t.x, t.y);
        if (b >= 0 && mainHasAny(b)) { pickMain = b; showDishPicker(); }
      }
      break;
    case PICK_DISH:
      if (t.wasClicked()) {
        int b = hitCell(DISH_GRID, t.x, t.y);
        if (b == N_DISHES) showMainPicker();
        else if (b >= 0 && PICK_ENABLED[pickMain][b]) startRecipe(pickMain, b);
      }
      break;
    case WRITING:
      // A drag scrolls back through what is written so far and stops the view
      // following; a tap stops the recipe early.
      if (dragScroll(t, false)) follow = false;
      if (t.wasClicked()) finishRecipe(true);
      else stepRecipe();
      break;
    case DONE: {
      dragScroll(t, true);
      if (t.wasClicked()) {
        int b = hitDoneButton(t.x, t.y);
        if (b == 0) startRecipe(pickMain, pickDish);
        else if (b == 1) showMainPicker();
      }
      break;
    }
  }
  if (state != WRITING) delay(10);
}
