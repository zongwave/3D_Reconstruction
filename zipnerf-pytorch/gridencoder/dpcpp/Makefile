CXX := icpx -fsycl -v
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
LDFLAGS += -L$(CONDA_ENV)/lib/python$(PYTHON_VERSION)/site-packages/torch/lib -lc10 -ltorch_global_deps -ltorch_cuda_linalg -lshm -ltorch_python -ltorch -ltorch_cuda -ltorch_cpu

# Rule to create the build directory if it doesn't exist
$(shell mkdir -p $(BUILD_DIR))

# Rule for compiling .cpp files and generating .o files in the build directory
$(BUILD_DIR)/%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $< -o $@

# List of object files in the build directory
OBJECTS := $(patsubst %.cpp,$(BUILD_DIR)/%.o,$(SOURCES))

# Target dynamic library
TARGET_LIB := _gridencoder_dpcpp.so

# Rule for generating the dynamic library
$(TARGET_LIB): $(OBJECTS)
	$(CXX) $(LDFLAGS) -shared -v $^ -o $@

# Rule to clean the build directory and remove the dynamic library
clean:
	rm -rf $(BUILD_DIR)
	rm -f $(TARGET_LIB)

