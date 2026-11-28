#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <queue>
#include <stdexcept>
#include <string>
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
  explicit Encoder(const vector<string> &words) : live(words.size(), 1) {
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
    return run(row, trace, omit, prefix, ring, back, ids, cost, traceStates);
  }
  Id run(string_view row, bool trace, Id omit, bool prefix, vector<Id> &ring,
         vector<Id> &back, vector<Id> &ids, vector<Id> &cost,
         vector<Id> &traceStates) const {
    if (prefix) {
      traceStates.resize(row.size());
      cost.resize(row.size() + 1);
      cost[0] = 0;
    }
    size_t mask = ring.size() - 1;
    ring[0] = 0;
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
      Id best = UINT32_MAX, chosen = c;
      for (Id hit = states[t].token ? t : states[t].output; hit;
           hit = states[hit].output) {
        Id id = states[hit].token, score = ring[(i - length[id]) & mask] + 1;
        if (live[id] && id != omit && score < best) {
          best = score;
          chosen = id;
        }
      }
      Id single = ring[(i - 1) & mask] + 1;
      if (single < best) {
        chosen = c;
        best = single;
      }
      if (prefix)
        cost[i] = best;
      if (trace)
        back[i - 1] = chosen;
      ring[i & mask] = best;
    }
    Id total = ring[row.size() & mask];
    if (trace) {
      ids.resize(total);
      size_t j = row.size();
      for (size_t i = total; i; --i) {
        Id w = back[j - 1];
        ids[i - 1] = w;
        j -= length[w];
      }
    }
    return total;
  }
};
