#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <vector>
using namespace std;
using Id = uint32_t;
struct Build {
  map<unsigned char, Id> child;
  Id token = 0;
};
struct State {
  Id base = 0, fail = 0, output = 0, token = 0;
  int first = 0, span = 0;
};
struct Encoder {
  vector<State> states;
  vector<Id> target, length = vector<Id>(256, 1), ring, back, ids;
  Id step(Id state, int c) const {
    const auto &s = states[state];
    unsigned delta = c - s.first;
    return delta < unsigned(s.span) ? target[s.base + delta] : 0;
  }
  vector<char> live;
  vector<Id> cost, traceStates;
  vector<double> logFrequency, scoreRing;
  explicit Encoder(const vector<string> &words, const vector<uint64_t> &counts = {})
      : live(words.size(), 1) {
    if (!counts.empty()) {
      if (counts.size() != words.size())
        throw invalid_argument("vocabulary count table has the wrong size");
      logFrequency.reserve(counts.size());
      for (auto count : counts)
        logFrequency.push_back(log1p(static_cast<double>(count)));
    }
    vector<Build> tree(1);
    size_t longest = 1;
    for (size_t i = 256; i < words.size(); ++i) {
      const auto &word = words[i];
      Id n = word.size();
      Id v = 0;
      for (unsigned char c : word) {
        auto [it, newNode] = tree[v].child.emplace(c, tree.size());
        v = it->second;
        if (newNode)
          tree.emplace_back();
      }
      if (tree[v].token)
        throw runtime_error("duplicate vocabulary entry");
      tree[v].token = length.size();
      length.push_back(n);
      longest = max<size_t>(longest, n);
    }
    size_t slots = 1;
    while (slots <= longest)
      slots *= 2;
    ring.resize(slots);
    if (!logFrequency.empty())
      scoreRing.resize(slots);
    states.resize(tree.size());
    for (size_t i = 0; i < tree.size(); ++i) {
      auto &node = states[i];
      node.token = tree[i].token;
      auto &ch = tree[i].child;
      if (ch.empty())
        continue;
      node.first = ch.begin()->first;
      node.span = ch.rbegin()->first - node.first + 1;
      node.base = target.size();
      target.resize(target.size() + node.span);
      for (auto [c, v] : ch)
        target[node.base + c - node.first] = v;
    }
    queue<Id> q;
    for (auto [c, v] : tree[0].child)
      q.push(v);
    while (!q.empty()) {
      Id v = q.front();
      q.pop();
      for (auto [c, w] : tree[v].child) {
        Id f = states[v].fail, t;
        while (!(t = step(f, c)) && f)
          f = states[f].fail;
        states[w].fail = t;
        states[w].output = states[t].token ? t : states[t].output;
        q.push(w);
      }
    }
  }
  Id encode(string_view row, bool trace, Id omit = 0, bool prefix = false) {
    return run(row, trace, omit, prefix, ring, back, ids, cost, traceStates,
               scoreRing);
  }
  void countTrainingRow(string_view row, vector<uint64_t> &counts) {
    run(row, true, 0, false, ring, back, ids, cost, traceStates, scoreRing,
        &counts);
  }
  Id run(string_view row, bool trace, Id omit, bool prefix, vector<Id> &ring,
         vector<Id> &back, vector<Id> &ids, vector<Id> &cost,
         vector<Id> &traceStates) const {
    vector<double> scores(trace && !logFrequency.empty() ? ring.size() : 0);
    return run(row, trace, omit, prefix, ring, back, ids, cost, traceStates,
               scores);
  }
  Id run(string_view row, bool trace, Id omit, bool prefix, vector<Id> &ring,
         vector<Id> &back, vector<Id> &ids, vector<Id> &cost,
         vector<Id> &traceStates, vector<double> &scores,
         vector<uint64_t> *counts = nullptr) const {
    if (prefix) {
      traceStates.resize(row.size());
      cost.resize(row.size() + 1);
      cost[0] = 0;
    }
    size_t mask = ring.size() - 1;
    ring[0] = 0;
    // Count-only mode needs just the shortest length.
    bool weighted = trace && !logFrequency.empty();
    if (weighted)
      scores[0] = 0;
    Id state = 0;
    if (trace)
      back.resize(row.size());
    for (size_t i = 1; i <= row.size(); ++i) {
      unsigned char c = row[i - 1];
      Id t;
      while (!(t = step(state, c)) && state)
        state = states[state].fail;
      state = t;
      if (prefix)
        traceStates[i - 1] = t;
      const Id first = states[t].token ? t : states[t].output;
      const size_t previous = (i - 1) & mask;
      const Id single = ring[previous] + 1;
      Id best = single, chosen = c;
      double maximum = weighted ? scores[previous] + logFrequency[c] : 0.0;
      for (Id hit = first; hit; hit = states[hit].output) {
        Id id = states[hit].token;
        if (!live[id] || id == omit)
          continue;
        size_t start = (i - length[id]) & mask;
        Id size = ring[start] + 1;
        if (size < best) {
          best = size;
          chosen = id;
          if (weighted)
            maximum = scores[start] + logFrequency[id];
        } else if (size == best) {
          if (weighted)
            maximum = max(maximum, scores[start] + logFrequency[id]);
          else if (id < chosen)
            chosen = id;
        }
      }
      if (weighted) {
        // Comparing candidates pairwise with a tolerance is non-transitive.
        // First find the true maximum, then compare every eligible edge to it.
        double chosenScore = 0;
        chosen = UINT32_MAX;
        auto consider = [&](Id id, size_t start) {
          double score = scores[start] + logFrequency[id];
          if (ring[start] + 1 == best && maximum - score <= 1e-10 && id < chosen) {
            chosen = id;
            chosenScore = score;
          }
        };
        consider(c, previous);
        for (Id hit = first; hit; hit = states[hit].output) {
          Id id = states[hit].token;
          if (live[id] && id != omit)
            consider(id, (i - length[id]) & mask);
        }
        scores[i & mask] = chosenScore;
      }
      if (prefix)
        cost[i] = best;
      if (trace)
        back[i - 1] = chosen;
      ring[i & mask] = best;
    }
    Id total = ring[row.size() & mask];
    if (trace) {
      if (!counts)
        ids.resize(total);
      size_t j = row.size();
      for (size_t i = total; i; --i) {
        Id w = back[j - 1];
        if (counts)
          ++(*counts)[w];
        else
          ids[i - 1] = w;
        j -= length[w];
      }
    }
    return total;
  }
};
