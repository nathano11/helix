# TAURUS SIGIL Standalone Native C11 Binary (ZERO Python, ZERO PyTorch, ZERO libcudart)
# Strict LF (CR=0). Only links against libc, libdl, and libm.

CC       ?= gcc
CFLAGS   ?= -O3 -std=c11 -Wall -Wextra -Wno-unused-function
LDFLAGS  ?=
LDLIBS   := -ldl -lm
TARGET   := taurus_sgl
SRC      := taurus_sgl.c

ifeq ($(OS),Windows_NT)
  TARGET := taurus_sgl.exe
  LDLIBS := -lm
endif

.PHONY: all clean self-test verify-zero-py

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(LDFLAGS) $(SRC) $(LDLIBS) -o $(TARGET)

self-test: $(TARGET)
	./$(TARGET) --self-test --cpu

verify-zero-py: $(TARGET)
	@echo "=== Binary size ==="
	@ls -lh $(TARGET)
	@echo "=== Dynamic library audit (ldd) ==="
	@ldd $(TARGET)
	@! ldd $(TARGET) | grep -iE "python|torch|cudart"

clean:
	rm -f $(TARGET) taurus_sgl taurus_sgl.exe

# ---- taurus_bpe: zero-dependency BPE tokenizer (parity CLI; library = taurus_bpe.c) ----
# `make taurus_bpe_cli`   (BPE_SAN=1 adds ASan/UBSan; needs a gcc/clang with libasan)
BPE_SRC := taurus_bpe.c taurus_bpe_cli.c
BPE_CLI := taurus_bpe_cli
ifeq ($(OS),Windows_NT)
  BPE_CLI := taurus_bpe_cli.exe
endif
ifeq ($(BPE_SAN),1)
  BPE_SANFLAGS := -fsanitize=address,undefined -fno-omit-frame-pointer -g
endif

.PHONY: taurus_bpe_cli bpe-clean
taurus_bpe_cli: $(BPE_CLI)

$(BPE_CLI): $(BPE_SRC) taurus_bpe.h taurus_bpe_tables.h
	$(CC) -O2 -std=c11 -Wall -Wextra -pedantic $(BPE_SANFLAGS) $(BPE_SRC) -o $(BPE_CLI)

bpe-clean:
	rm -f taurus_bpe_cli taurus_bpe_cli.exe
