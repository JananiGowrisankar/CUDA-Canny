NVCC     ?= nvcc
CXX      ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -I.
NVCCFLAGS ?= -O3 -std=c++17 -I.

BUILD := build
OBJS  := $(BUILD)/main.o $(BUILD)/image_io.o $(BUILD)/canny_cpu.o \
         $(BUILD)/canny_gpu.o
HDRS  := $(wildcard src/*.h)

.PHONY: all run lint clean

all: canny

canny: $(OBJS)
	$(NVCC) $(OBJS) -o $@ -lstdc++fs

$(BUILD)/%.o: src/%.cc $(HDRS) | $(BUILD)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/%.o: src/%.cu $(HDRS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILD):
	mkdir -p $(BUILD)

run: canny
	./run.sh

lint:
	cpplint --repository=. --extensions=cc,cu,h --headers=h src/*

clean:
	rm -rf $(BUILD) canny
