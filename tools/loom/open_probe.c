// Opens a Loom package through libloom_text_embed and prints the outcome.
//
// The provider path Gufo uses (`gufo prompt -m <package>`) truncates the Loom
// error to 2048 bytes; this probe keeps 1 MiB so a census can name every
// failing kernel. It is the merge gate for an XDNA program set: a package is
// mergeable only when `open rc=0` prints `OPEN OK`.
//
//   cc -O2 -o build/release/loom_open_probe tools/loom/open_probe.c \
//     -Isrc/models/loom/embed -ldl
//   LD_LIBRARY_PATH=<xrt>/lib build/release/loom_open_probe \
//     <libloom_text_embed.so> xdna://0 <package> <preset> [memory_mib]
//
// `device` is "null" to let Loom open its default device (the GPU preset path).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "loom_text_embed.h"

typedef int (*open_fn)(const loom_text_embed_options_t*, loom_text_embed_t**,
                       char*, size_t);
typedef void (*close_fn)(loom_text_embed_t*);
typedef const char* (*err_fn)(const loom_text_embed_t*);

int main(int argc, char** argv) {
  if (argc < 5) {
    fprintf(stderr,
            "usage: %s <libloom_text_embed.so> <device|null> <package> "
            "<preset> [memory_mib]\n",
            argv[0]);
    return 2;
  }
  const char* so = argv[1];
  const char* uri = argv[2];
  const char* model = argv[3];
  const char* preset = argv[4];
  void* h = dlopen(so, RTLD_NOW | RTLD_LOCAL);
  if (!h) {
    fprintf(stderr, "dlopen failed: %s\n", dlerror());
    return 2;
  }
  open_fn open = (open_fn)dlsym(h, "loom_text_embed_open");
  close_fn close = (close_fn)dlsym(h, "loom_text_embed_close");
  err_fn err = (err_fn)dlsym(h, "loom_text_embed_error");
  if (!open || !close) {
    fprintf(stderr, "dlsym failed: %s\n", dlerror());
    return 2;
  }
  loom_text_embed_options_t opts;
  memset(&opts, 0, sizeof(opts));
  opts.model_path = model;
  opts.preset = preset;
  opts.device_uri = strcmp(uri, "null") == 0 ? NULL : uri;
  opts.memory_bytes =
      (argc > 5 ? strtoull(argv[5], NULL, 10) : 12288ull) * 1024 * 1024;
  opts.rows = 1;
  static char error[1 << 20];
  loom_text_embed_t* embed = NULL;
  int rc = open(&opts, &embed, error, sizeof(error));
  printf("open rc=%d uri=%s preset=%s\n", rc, uri, preset);
  if (rc != 0) {
    printf("error buffer: %s\n", error);
    if (embed && err) printf("embed error: %s\n", err(embed));
    return 1;
  }
  printf("OPEN OK\n");
  if (embed) close(embed);
  return 0;
}
