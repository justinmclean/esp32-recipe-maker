/* Recipe Maker on a computer: the same model file, inference code (firmware/src/llm.h),
 * prompts and sampling as the device, with the same 8-bit arithmetic, printing the
 * recipe as it is written.
 *
 *   cc -O2 -o recipe host/recipe.c -lm
 *   ./recipe pumpkin soup            a main and a kind of dish
 *   ./recipe chicken curry -n 3      three recipes
 *   ./recipe -t 0.8 -s 7 beef stew   temperature and random seed
 *   ./recipe --list                  the mains and dishes, and which pairs work
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>

#define LLM_INT8_ACT 1
#include "../firmware/src/llm.h"
#include "../firmware/src/picks.h"
#include "../firmware/src/vocab.h"

#define N_GENERATE 240   /* as on the device */
#define TOP_K 40

static uint64_t rng_state;
static uint32_t rnd(void) {   /* xorshift64 */
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
  return (uint32_t)rng_state;
}

/* Top-k sampling, as the device's sample(). */
static int sample(const float *logits, int n, float temperature) {
  int idx[TOP_K];
  float val[TOP_K], pr[TOP_K];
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
  for (int i = 0; i < cnt; i++) { pr[i] = expf((val[i] - mx) / temperature); sum += pr[i]; }
  float r = (rnd() / 4294967296.0f) * sum;
  for (int i = 0; i < cnt; i++) { r -= pr[i]; if (r <= 0.f) return idx[i]; }
  return idx[cnt - 1];
}

static int find(const char *const *labels, int n, const char *word) {
  for (int i = 0; i < n; i++) if (!strcasecmp(labels[i], word)) return i;
  return -1;
}

static void list_picks(void) {
  printf("%-10s", "");
  for (int d = 0; d < N_DISHES; d++) printf(" %-8s", DISH_LABEL[d]);
  printf("\n");
  for (int m = 0; m < N_MAINS; m++) {
    printf("%-10s", MAIN_LABEL[m]);
    for (int d = 0; d < N_DISHES; d++) printf(" %-8s", PICK_ENABLED[m][d] ? "yes" : "-");
    printf("\n");
  }
}

int main(int argc, char **argv) {
  const char *model_path = "firmware/model/model.bin", *words[2] = {0, 0};
  int count = 1, nw = 0;
  float temperature = 0.7f;
  rng_state = (uint64_t)time(NULL) * 2654435761ULL + 1;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) count = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = atof(argv[++i]);
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) rng_state = strtoull(argv[++i], 0, 10) * 2654435761ULL + 1;
    else if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
    else if (!strcmp(argv[i], "--list")) { list_picks(); return 0; }
    else if (nw < 2) words[nw++] = argv[i];
    else { nw = 3; break; }
  }
  if (nw != 2) {
    fprintf(stderr, "usage: recipe [-n count] [-t temperature] [-s seed] [-m model.bin] <main> <dish>\n"
                    "       recipe --list\n");
    return 1;
  }
  int mi = find(MAIN_LABEL, N_MAINS, words[0]), di = find(DISH_LABEL, N_DISHES, words[1]);
  if (mi < 0 || di < 0) { fprintf(stderr, "unknown main or dish: see recipe --list\n"); return 1; }
  if (!PICK_ENABLED[mi][di]) {
    fprintf(stderr, "%s %s has too few training recipes: see recipe --list\n", MAIN_LABEL[mi], DISH_LABEL[di]);
    return 1;
  }

  FILE *f = fopen(model_path, "rb");
  if (!f) { fprintf(stderr, "can't open %s (run from the repo root, or pass -m)\n", model_path); return 1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *base = malloc(n);
  if (fread(base, 1, n, f) != (size_t)n) return 1;
  fclose(f);
  Model m;
  if (llm_load(base, &m) || m.out_vocab != VOCAB_N) { fprintf(stderr, "not the recipe model\n"); return 1; }
  /* Stage weights to int8, as the device does, so the arithmetic matches it. */
  llm_stage_core_int8_alloc(&m, malloc);
  void *head = malloc(llm_stage_int8_bytes(&m.out_head));
  llm_stage_int8(&m.out_head, head);
  Cfg *c = &m.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  Scratch s;
  s.x = malloc(D * 4); s.h = malloc((F > D ? F : D) * 4); s.qkv = malloc(3 * D * 4); s.att = malloc(D * 4);
  s.g1 = malloc(F * 4); s.g2 = malloc((P > F ? P : F) * 4); s.ple = malloc(L * P * 4);
  s.tmpP = malloc(L * P * 4); s.trow = malloc(L * P * 4); s.scores = malloc(S * 4);
  s.logits = malloc(m.out_vocab * 4);
  s.kcache = malloc((size_t)L * S * D * 4); s.vcache = malloc((size_t)L * S * D * 4);

  for (int k = 0; k < count; k++) {
    if (k) printf("\n----\n\n");
    int pos = 0;
    for (int i = 0; i < PROMPT_LEN[mi][di]; i++) llm_forward(&m, PROMPT_IDS[mi][di][i], pos++, &s);
    int max_steps = S - pos < N_GENERATE ? S - pos : N_GENERATE;
    for (int step = 0; step < max_steps; step++) {
      int tok = sample(s.logits, m.out_vocab, temperature);
      if (tok == EOT_ID) break;
      fwrite(VOCAB_BLOB + VOCAB_OFF[tok], 1, VOCAB_OFF[tok + 1] - VOCAB_OFF[tok], stdout);
      fflush(stdout);
      llm_forward(&m, tok, pos++, &s);
    }
    printf("\n");
  }
  return 0;
}
