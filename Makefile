CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++17
all: trainer encode decode
trainer: train.cpp matcher.hpp training_graph.hpp prefix_candidates.hpp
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

research/tables: research/interaction_tables.cpp matcher.hpp vocabulary.hpp
	$(CXX) $(CXXFLAGS) research/interaction_tables.cpp -o $@

research/warm: train.cpp matcher.hpp research/legacy_seed.hpp prefix_candidates.hpp
	$(CXX) $(CXXFLAGS) -DMINPIECE_REFIT_SEED -fopenmp train.cpp -o $@
.PHONY: research-tools
research-tools: research/warm research/tables

tests/compiled: tests/compiled.cpp train.cpp matcher.hpp training_graph.hpp prefix_candidates.hpp
	$(CXX) $(CXXFLAGS) -fopenmp $< -o $@

test: test-exchanges
.PHONY: test-exchanges
test-exchanges: tests/compiled
	OMP_NUM_THREADS=1 ./tests/compiled
