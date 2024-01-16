ifndef DEVICE
    DEVICE=NVIDIA_GPU
endif

ifeq ($(DEVICE), NVIDIA_GPU)
    SYCLTARGETS=nvptx64-nvidia-cuda
    CXXFLAGS += -DNVIDIA_GPU=1
else ifeq ($(DEVICE), INTEL_GPU)
    SYCLTARGETS="spir64_gen"
    CXXFLAGS += -DINTEL_GPU=1
else
    SYCLTARGETS="spir64_x86_64"
endif

#CXX := icpx -fsycl -v -fsycl-targets=$(SYCLTARGETS)
CXX := clang++ -fsycl -fsycl-targets=$(SYCLTARGETS) -Xclang -fdenormal-fp-math=ieee -Wpass-failed 

LD := ld
SOURCES := $(wildcard *.cpp)

ifeq ($(DEVICE), INTEL_GPU)
CXX += -Xs "-device dg2" -v
endif

# Output directory for .o files and dynamic library
BUILD_DIR = build

SOFLAGS = -shared

CONDA_ENV = $(CONDA_PREFIX)
PYTHON_VERSION = $(shell python -c 'import sys; print(str(sys.version_info[0]) + "." + str(sys.version_info[1]))')

CURRENT_PATH = $(shell pwd)
#INC_PATH += -I$(CURRENT_PATH)/third_party
#print_current_path:
#	@echo $(CURR_PATH)

INC_PATH = -I$(CONDA_ENV)/include/python$(PYTHON_VERSION)
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/include/torch/csrc/api/include
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/include
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/include/ATen
INC_PATH += -I$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/numpy/core/include
INC_PATH += -I$(CURRENT_PATH)/third_party/glm

CXXFLAGS += $(INC_PATH)
CXXFLAGS += -fPIC -Ofast -std=c++17
#CXXFLAGS += -Wno-deprecated-declarations

LDFLAGS += -L$(CONDA_ENV)/lib -lpython$(PYTHON_VERSION)
#LDFLAGS += -L$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/lib -lc10 -ltorch_global_deps -ltorch_cuda_linalg -lshm -ltorch_python -ltorch -ltorch_cuda -ltorch_cpu
LDFLAGS += -L$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/lib -lc10 -ltorch_python -ltorch -ltorch_cpu

# Rule to create the build directory if it doesn't exist
$(shell mkdir -p $(BUILD_DIR))
$(shell mkdir -p $(BUILD_DIR)/cuda_rasterizer)

SOURCES_DIFF_RASTERIZATION := rasterize_points.dp.cpp ext.dp.cpp cuda_rasterizer/rasterizer_impl.dp.cpp cuda_rasterizer/forward.dp.cpp cuda_rasterizer/backward.dp.cpp

# List of object files for gridencoder module
OBJECTS_DIFF_RASTERIZATION := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SOURCES_DIFF_RASTERIZATION))

# Target dynamic library for gridencoder module
DIFF_RASTERIZATION_LIB := diff_gaussian_rasterization.so

TARGET_LIBS = $(DIFF_RASTERIZATION_LIB)

# Rule for creating the build directory
$(shell mkdir -p $(BUILD_DIR))

# Rule for compiling .cpp files and generating .o files in the build directory
$(BUILD_DIR)/%.o: %.cpp
	$(CXX) $(CXXFLAGS) -v -c $< -o $@

# Default target
.PHONY: all
all: $(DIFF_RASTERIZATION_LIB)

$(DIFF_RASTERIZATION_LIB): $(OBJECTS_DIFF_RASTERIZATION)
	$(CXX) $(LDFLAGS) -shared $^ -o $@

.PHONY: clean
clean:
	rm -rf $(BUILD_DIR) $(DIFF_RASTERIZATION_LIB)

