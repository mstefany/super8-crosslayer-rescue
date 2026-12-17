CXX ?= g++
CXXFLAGS ?= -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra
BUILD_DIR ?= build

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
    LDFLAGS += -ldl -lm
else
    LDFLAGS += -lm
endif

TARGET := $(BUILD_DIR)/restore_engine

.PHONY: all clean

all: $(TARGET)

$(TARGET): src/restore_engine.cpp
	@mkdir -p $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) src/restore_engine.cpp $(LDFLAGS) -o $(TARGET)

clean:
	rm -rf $(BUILD_DIR)
