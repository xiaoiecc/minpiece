CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17
all: trainer encode decode
trainer: train.cpp matcher.hpp
	$(CXX) $(CXXFLAGS) -fopenmp train.cpp -o trainer
encode: encode.cpp matcher.hpp vocabulary.hpp
	$(CXX) $(CXXFLAGS) encode.cpp -o encode
decode: decode.cpp vocabulary.hpp
	$(CXX) $(CXXFLAGS) decode.cpp -o decode
.PHONY: all

PYTHON ?= python3
.PHONY: test
test: all
	OMP_NUM_THREADS=2 $(PYTHON) tests/check_limits.py
	OMP_NUM_THREADS=2 $(PYTHON) tests/verify.py
	OMP_NUM_THREADS=1 $(PYTHON) tests/exhaustive.py ./train
	$(PYTHON) tests/reference.py
