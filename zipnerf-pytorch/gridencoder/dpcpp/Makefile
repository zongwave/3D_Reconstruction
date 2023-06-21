ifndef DEVICE
    DEVICE=NVIDIA_GPU
endif

ifeq ($(DEVICE), NVIDIA_GPU)
    SYCLTARGETS="nvptx64-nvidia-cuda"
    CXXFLAGS += -DNVIDIA_GPU=1
else ifeq ($(DEVICE), INTEL_GPU)
    SYCLTARGETS="spir64_gen"
    CXXFLAGS += -DINTEL_GPU=1
else
    SYCLTARGETS="spir64_x86_64"
endif

#CXX := icpx -fsycl -v
CXX := clang++ -fsycl -fsycl-targets=$(SYCLTARGETS)

LD := ld
SOURCES := $(wildcard *.cpp)

# Output directory for .o files and dynamic library
BUILD_DIR = build

SOFLAGS = -shared

CONDA_ENV = $(CONDA_PREFIX)
PYTHON_VERSION = $(shell python -c "import sys; print(sys.version[:3])")

INC_PATH = -I$(CONDA_ENV)/include/python$(PYTHON_VERSION)
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/include/torch/csrc/api/include
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/include
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/include/ATen
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/numpy/core/include

CXXFLAGS += $(INC_PATH)
CXXFLAGS += -fPIC -g -Ofast

LDFLAGS += -L$(CONDA_ENV)/lib -lpython$(PYTHON_VERSION)
#LDFLAGS += -L$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/lib -lc10 -ltorch_global_deps -ltorch_cuda_linalg -lshm -ltorch_python -ltorch -ltorch_cuda -ltorch_cpu
LDFLAGS += -L$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/lib -lc10 -ltorch_global_deps -lshm -ltorch_python -ltorch -ltorch_cpu

# Rule to create the build directory if it doesn't exist
$(shell mkdir -p $(BUILD_DIR))

SOURCES_GRIDENCODER := bindings.cpp gridencoder.dp.cpp
SOURCES_TEST := bindings_test.cpp matrix_multiplication.cpp

# List of object files for gridencoder module
OBJECTS_GRIDENCODER := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SOURCES_GRIDENCODER))

# List of object files for test module
OBJECTS_TEST := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SOURCES_TEST))

# Target dynamic library for gridencoder module
GRIDENCODER_LIB := _gridencoder_dpcpp.so

# Target dynamic library for test module
TEST_LIB := _test_dpcpp.so

TARGET_LIBS = $(GRIDENCODER_LIB) $(TEST_LIB)

# Rule for creating the build directory
$(shell mkdir -p $(BUILD_DIR))

# Rule for compiling .cpp files and generating .o files in the build directory
$(BUILD_DIR)/%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Default target
.PHONY: all
all: $(GRIDENCODER_LIB)
ifeq ($(BUILD_TEST_MODULE), 1)
all: $(TEST_LIB)
endif

$(GRIDENCODER_LIB): $(OBJECTS_GRIDENCODER)
	$(CXX) $(LDFLAGS) -shared $^ -o $@

$(TEST_LIB): $(OBJECTS_TEST)
	$(CXX) $(LDFLAGS) -shared $^ -o $@

.PHONY: clean
clean:
	rm -rf $(BUILD_DIR) $(GRIDENCODER_LIB) $(TEST_LIB)

