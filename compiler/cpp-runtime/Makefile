CXX ?= g++
AR ?= ar
CXXFLAGS ?= -std=c++17 -O3 -funroll-loops -Wall -Wextra -fPIC -Iinclude
LDFLAGS ?= -ldl

BUILD_DIR = build
LIB = $(BUILD_DIR)/liblityx_rt.a
SHARED_LIB = $(BUILD_DIR)/liblityx_rt.so
TEST_BIN = $(BUILD_DIR)/test_runtime_gc

OBJS = $(BUILD_DIR)/lityx_gc.o $(BUILD_DIR)/lityx_runtime.o $(BUILD_DIR)/lityx_stdlib.o $(BUILD_DIR)/lityx_gl_backend.o $(BUILD_DIR)/lityx_c_api.o

.PHONY: all shared clean test

all: $(LIB)

shared: $(SHARED_LIB)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/lityx_gc.o: src/lityx_gc.cpp include/lityx_gc.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/lityx_runtime.o: src/lityx_runtime.cpp include/lityx_runtime.hpp include/lityx_gc.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/lityx_stdlib.o: src/lityx_stdlib.cpp include/lityx_runtime.hpp include/lityx_gc.hpp include/lityx_gl_backend.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DLITYX_SEPARATE_GL_BACKEND -c $< -o $@

$(BUILD_DIR)/lityx_gl_backend.o: src/lityx_gl_backend.cpp include/lityx_gl_backend.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/lityx_c_api.o: src/lityx_c_api.cpp include/lityx_c_api.h include/lityx_runtime.hpp include/lityx_gc.hpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -DLITYX_BUILD_SHARED -c $< -o $@

$(LIB): $(OBJS)
	$(AR) rcs $@ $^

$(SHARED_LIB): $(OBJS)
	$(CXX) -shared -o $@ $^ $(LDFLAGS)

test: $(LIB)
	$(CXX) $(CXXFLAGS) tests/test_runtime_gc.cpp $(LIB) -o $(TEST_BIN) $(LDFLAGS)
	./$(TEST_BIN)

clean:
	rm -rf $(BUILD_DIR)
