CXX      ?= g++
CXXFLAGS ?= -O3
WARN     := -Wall -Wextra -Wpedantic -Werror
STD      := -std=c++17
LDLIBS   += -lOpenCL
PYTHON   ?= python3
PORT     ?= 8080

LIB_SRC  := $(filter-out src/main.cpp,$(wildcard src/*.cpp))
LIB_OBJ  := $(LIB_SRC:src/%.cpp=build/%.o)
SAN_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined
SAN_OBJ  := $(LIB_SRC:src/%.cpp=build/san/%.o) build/san/test_main.o

.PHONY: all test test-web sanitize bench quick web clean

all: build/hcbench

build/hcbench: build/main.o $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/tests: build/test_main.o $(LIB_OBJ)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/tests_san: $(SAN_OBJ)
	$(CXX) $(SAN_FLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/%.o: src/%.cpp | build/san
	$(CXX) $(STD) $(CXXFLAGS) $(CPPFLAGS) $(WARN) -MMD -MP -c $< -o $@

build/test_main.o: tests/test_main.cpp | build/san
	$(CXX) $(STD) $(CXXFLAGS) $(CPPFLAGS) $(WARN) -MMD -MP -c $< -o $@

build/san/%.o: src/%.cpp | build/san
	$(CXX) $(STD) $(SAN_FLAGS) $(CPPFLAGS) $(WARN) -MMD -MP -c $< -o $@

build/san/test_main.o: tests/test_main.cpp | build/san
	$(CXX) $(STD) $(SAN_FLAGS) $(CPPFLAGS) $(WARN) -MMD -MP -c $< -o $@

build/san:
	mkdir -p $@

test: build/tests
	./build/tests

test-web: build/hcbench
	$(PYTHON) tests/test_server.py

# ASan + UBSan + leak checking. Leaks inside the OpenCL driver are suppressed.
sanitize: build/tests_san
	ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 \
	LSAN_OPTIONS=suppressions=tests/lsan.supp:print_suppressions=0 ./build/tests_san

bench: build/hcbench
	./build/hcbench

quick: build/hcbench
	./build/hcbench --quick

web: build/hcbench
	$(PYTHON) web/server.py --port $(PORT) --allow-run

clean:
	rm -rf build

-include $(wildcard build/*.d build/san/*.d)
