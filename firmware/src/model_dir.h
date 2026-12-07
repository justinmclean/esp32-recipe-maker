// Finds a model by name in the "model" partition's lookup table, so models can move without
// rebuilding the apps that use them. The table is the partition's last 4 KB, written by
// esp-workshop/scripts/model_table.py:
//   "MDIR", a uint32 count, then per model: a name (24 bytes, zero padded), a uint32
//   offset within the partition (64 KB aligned, for mmap) and a uint32 size, little endian.
// Returns the model's offset within the partition, or fallback when there is no table or the
// table has no model of that name.
#pragma once
#include <string.h>
#include "esp_partition.h"

static size_t model_dir_find(const esp_partition_t *part, const char *name, size_t fallback) {
  struct { char magic[4]; uint32_t count; } hdr;
  struct { char name[24]; uint32_t offset, size; } e;
  if (!part || part->size < 0x2000) return fallback;
  size_t at = part->size - 0x1000;
  if (esp_partition_read(part, at, &hdr, sizeof hdr) != ESP_OK || memcmp(hdr.magic, "MDIR", 4) ||
      hdr.count > (0x1000 - sizeof hdr) / sizeof e)
    return fallback;
  for (uint32_t i = 0; i < hdr.count; i++) {
    if (esp_partition_read(part, at + sizeof hdr + i * sizeof e, &e, sizeof e) != ESP_OK) break;
    if (!strncmp(e.name, name, sizeof e.name) && e.offset % 0x10000 == 0 && e.offset + e.size <= at)
      return e.offset;
  }
  return fallback;
}
