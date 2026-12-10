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
