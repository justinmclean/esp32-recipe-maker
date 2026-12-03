/* Run any esp32-ai model.bin on a computer with the device's inference code
 * (firmware/src/llm.h), 8-bit arithmetic and top-k sampling. A cut-down host/recipe.c
 * from esp32-recipe-maker: the prompt is given as token ids, so it works for any subject.
 *
 * Put it in host/ of an esp32-recipe-maker checkout, regenerate firmware/src/vocab.h from
 * your tokenizer (tools/make_vocab_h.py), then:
 *
 *   cc -O2 -o run host/run.c -lm
 *   ./run -m model.bin [-n count] [-t temperature] [-s seed] <prompt token ids...>
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LLM_INT8_ACT 1
#include "../firmware/src/llm.h"
#include "../firmware/src/vocab.h"

#define EOT_ID 0         /* <|endoftext|> is the tokenizer's first token */
#define N_GENERATE 240
#define TOP_K 40
#define MAX_PROMPT 128

static uint64_t rng_state;
static uint32_t rnd(void) {   /* xorshift64 */
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
  return (uint32_t)rng_state;
}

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

static void put_token(int t) {
  fwrite(VOCAB_BLOB + VOCAB_OFF[t], 1, VOCAB_OFF[t + 1] - VOCAB_OFF[t], stdout);
  fflush(stdout);
}

int main(int argc, char **argv) {
  const char *model_path = "firmware/model/model.bin";
  int count = 1, ids[MAX_PROMPT], n_ids = 0;
  float temperature = 0.7f;
  rng_state = (uint64_t)time(NULL) * 2654435761ULL + 1;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "-n") && i + 1 < argc) count = atoi(argv[++i]);
    else if (!strcmp(argv[i], "-t") && i + 1 < argc) temperature = atof(argv[++i]);
    else if (!strcmp(argv[i], "-s") && i + 1 < argc) rng_state = strtoull(argv[++i], 0, 10) * 2654435761ULL + 1;
    else if (!strcmp(argv[i], "-m") && i + 1 < argc) model_path = argv[++i];
    else if (n_ids < MAX_PROMPT) ids[n_ids++] = atoi(argv[i]);
  }
  if (!n_ids) {
    fprintf(stderr, "usage: run [-m model.bin] [-n count] [-t temperature] [-s seed] <prompt token ids...>\n");
    return 1;
  }

  FILE *f = fopen(model_path, "rb");
  if (!f) { fprintf(stderr, "can't open %s\n", model_path); return 1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *base = malloc(n);
  if (fread(base, 1, n, f) != (size_t)n) return 1;
  fclose(f);
  Model m;
  if (llm_load(base, &m) || m.out_vocab != VOCAB_N) {
    fprintf(stderr, "model and vocab.h don't match: regenerate vocab.h from this model's tokenizer\n");
    return 1;
  }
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
    if (k) printf("\n----\n");
    int pos = 0;
    for (int i = 0; i < n_ids; i++) { put_token(ids[i]); llm_forward(&m, ids[i], pos++, &s); }
    int max_steps = S - pos < N_GENERATE ? S - pos : N_GENERATE;
    for (int step = 0; step < max_steps; step++) {
      int tok = sample(s.logits, m.out_vocab, temperature);
      if (tok == EOT_ID) break;
      put_token(tok);
      llm_forward(&m, tok, pos++, &s);
    }
    printf("\n");
  }
  return 0;
}
