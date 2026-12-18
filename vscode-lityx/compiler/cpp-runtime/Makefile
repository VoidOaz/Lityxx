CXX ?= g++
AR ?= ar
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Iinclude

BUILD_DIR = build
LIB = $(BUILD_DIR)/liblityx_rt.a
TEST_BIN = $(BUILD_DIR)/test_runtime_gc

OBJS = $(BUILD_DIR)/lityx_gc.o $(BUILD_DIR)/lityx_runtime.o $(BUILD_DIR)/lityx_stdlib.o

.PHONY: all clean test

all: $(LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/lityx_gc.o: src/lityx_gc.cpp include/lityx_gc.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/lityx_runtime.o: src/lityx_runtime.cpp include/lityx_runtime.hpp include/lityx_gc.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/lityx_stdlib.o: src/lityx_stdlib.cpp include/lityx_runtime.hpp include/lityx_gc.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

test: $(LIB)
	$(CXX) $(CXXFLAGS) tests/test_runtime_gc.cpp $(LIB) -o $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
