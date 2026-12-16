// Finds a model in flash, else reads it from the SD card into PSRAM, so an app runs whether
// its model was written into the "model" partition or copied onto the card. On the card it is
// /models/<name>/model.bin, <name> being its name in model_dir.h's lookup table.
// ok(base) checks the model is the right one (llm_load and the vocabulary size) and binds it;
// a model it refuses is unmapped or freed. Both return the model, or NULL.
#pragma once
#include <SPI.h>
#include <SD.h>
#include "esp_heap_caps.h"
#include "esp_partition.h"
#include "model_dir.h"

// In the "model" partition, at the offset the lookup table gives for name, else fallback.
static const uint8_t *model_flash(const char *name, size_t fallback, bool (*ok)(const uint8_t *)) {
  const esp_partition_t *part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, (esp_partition_subtype_t)0x40, "model");
  if (!part) return NULL;
  size_t off = model_dir_find(part, name, fallback);
  if (off >= part->size) return NULL;
  const void *base;
  esp_partition_mmap_handle_t h;
  if (esp_partition_mmap(part, off, part->size - off, ESP_PARTITION_MMAP_DATA, &base, &h) != ESP_OK) return NULL;
  if (ok((const uint8_t *)base)) return (const uint8_t *)base;
  esp_partition_munmap(h);
  return NULL;
}

// Read whole into 16-byte aligned PSRAM, where it stays: the model is used in place.
static const uint8_t *model_card(const char *name, bool (*ok)(const uint8_t *)) {
  char path[64];
  snprintf(path, sizeof path, "/sd/models/%s/model.bin", name);
  uint32_t t0 = millis();
  SPI.begin(36, 35, 37, 4);                       // CoreS3: the card shares its bus with the screen
  if (!SD.begin(4, SPI, 25000000, "/sd", 5, false)) return NULL;
  uint8_t *buf = NULL;
  FILE *f = fopen(path, "rb");
  if (f) {
    fseek(f, 0, SEEK_END);
    long n = ftell(f), got = 0;
    fseek(f, 0, SEEK_SET);
    if (n > 0) buf = (uint8_t *)heap_caps_aligned_alloc(16, n, MALLOC_CAP_SPIRAM);
    while (buf && got < n) {
      size_t r = fread(buf + got, 1, n - got < 32768 ? n - got : 32768, f);
      if (!r) break;
      got += r;
    }
    fclose(f);
    if (buf && (got != n || !ok(buf))) { heap_caps_free(buf); buf = NULL; }
    if (buf) Serial.printf("%s: %ld bytes from the card in %lu ms\n", path, n, (unsigned long)(millis() - t0));
  }
  SD.end();
  return buf;
}
