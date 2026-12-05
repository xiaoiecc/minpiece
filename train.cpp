#include "matcher.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>
using namespace std;
using Id = uint32_t;
using Wide = uint64_t;
#include <omp.h>
#include <string_view>
#include <sys/resource.h>
#include <unistd.h>
// Byte fallback makes encoding lossless even when training records contain
// binary data.
static bool utf8 = true;
#ifdef MINPIECE_REFIT_SEED
constexpr bool prepareRefit = true;
#else
constexpr bool prepareRefit = false;
#endif
bool validUtf8(string_view row) {
  for (size_t i = 0; i < row.size();) {
    unsigned c = uint8_t(row[i++]);
    if (c < 128)
      continue;
    unsigned n = c < 224 ? 1 : c < 240 ? 2 : 3;
    if (c < 194 || c > 244 || n > row.size() - i)
      return false;
    unsigned next = uint8_t(row[i]);
    if ((c == 224 && next < 160) || (c == 237 && next >= 160) ||
        (c == 240 && next < 144) || (c == 244 && next >= 144))
      return false;
    for (unsigned j = 0; j < n; ++j)
      if ((uint8_t(row[i++]) & 192) != 128)
        return false;
  }
  return true;
}
static string dataBytes;
static vector<Id> recordEnds{0};
#ifdef MINPIECE_REFIT_SEED
#include "research/legacy_seed.hpp"
#else
#include "training_graph.hpp"
#endif
struct Candidate {
  Id pos, len, count;
};
struct Better {
  bool operator()(Candidate a, Candidate b) const {
    if (a.count != b.count)
      return a.count > b.count;
    if (a.len != b.len)
      return a.len < b.len;
    return a.pos < b.pos;
  }
};
using Heap = priority_queue<Candidate, vector<Candidate>, Better>;
void push(Heap &heap, Candidate x, size_t k) {
  if (heap.size() < k)
    heap.push(x);
  else if (Better{}(x, heap.top())) {
    heap.pop();
    heap.push(x);
  }
}
#include "prefix_candidates.hpp"
template <class U> vector<Candidate> collect(size_t k, Id limit) {
  vector<U> horizon(dataBytes.size());
  vector<Id> off(65537);
  for (size_t r = 1; r < recordEnds.size(); ++r)
    for (Id i = recordEnds[r - 1]; i < recordEnds[r]; ++i) {
      horizon[i] = min(limit, recordEnds[r] - i);
      if (horizon[i] >= 2 && (!utf8 || (uint8_t(dataBytes[i]) & 192) != 128))
        ++off[1 + 256 * uint8_t(dataBytes[i]) + uint8_t(dataBytes[i + 1])];
    }
  partial_sum(off.begin(), off.end(), off.begin());
  // Allow log2(K) candidate slots per output slot, capped at the largest
  // table whose byte-endpoint cache fits in a 16-bit token ID when possible.
  const size_t budgetBits = 32 - __builtin_clz(unsigned(k));
  const size_t shortIdCapacity = UINT16_MAX - 256;
  k = min(max(k, shortIdCapacity), k * budgetBits);

  Heap pool;
  // Materialize one half of the suffix positions at a time. Splitting at a
  // prefix boundary preserves the complete occurrence list of every phrase.
  Id middle = lower_bound(off.begin(), off.end(), off.back() / 2) - off.begin();
  for (auto [begin, end] : {pair<Id, Id>{0, middle}, {middle, 65536}}) {
    if (off[begin] == off[end])
      continue;
    vector<Id> cursor(off.begin() + begin, off.begin() + end);
    for (Id &x : cursor)
      x -= off[begin];
    vector<Id> pos(off[end] - off[begin]);
    for (Id i = 0; i < horizon.size(); ++i) {
      if (horizon[i] < 2 || (utf8 && (uint8_t(dataBytes[i]) & 192) == 128))
        continue;
      Id bucket = 256 * uint8_t(dataBytes[i]) + uint8_t(dataBytes[i + 1]);
      if (bucket >= begin && bucket < end)
        pos[cursor[bucket - begin]++] = i;
    }
// A two-byte prefix is a complete, disjoint suffix-array bucket.
#pragma omp parallel
  {
    Heap local;
#ifdef MINPIECE_REFIT_SEED
    vector<pair<Id, Id>> stack;
#else
    PrefixBuckets<U> buckets{horizon, pos, local, k, limit, {}, {}};
#endif
#pragma omp for schedule(dynamic, 32)
    for (Id bucket = begin; bucket < end; ++bucket) {
      auto first = off[bucket] - off[begin],
           stop = off[bucket + 1] - off[begin];
      if (first == stop)
        continue;
#ifdef MINPIECE_REFIT_SEED
      sort(pos.begin() + first, pos.begin() + stop, [&](Id a, Id b) {
        int cmp = memcmp(dataBytes.data() + a + 2, dataBytes.data() + b + 2,
                         min(horizon[a], horizon[b]) - 2);
        return cmp ? cmp < 0 : horizon[a] < horizon[b];
      });
      stack.clear();
      for (Id i = first; i < stop; ++i) {
        Id p = pos[i], common = 1, lo = i;
        if (i + 1 < stop) {
          Id q = pos[i + 1];
          common = 2;
          while (common < min(horizon[p], horizon[q]) &&
                 dataBytes[p + common] == dataBytes[q + common])
            ++common;
        }
        while (!stack.empty() && stack.back().second > common) {
          auto [a, len] = stack.back();
          stack.pop_back();
          lo = a;
          auto &heap = local;
          Candidate v{pos[a], len, i + 1 - a};
          if (heap.size() == k && !Better{}(v, heap.top()))
            continue;
          auto lead = uint8_t(dataBytes[v.pos]);
          if (utf8 && (lead & 192) == 128)
            continue;
          if (utf8 && horizon[v.pos] > len &&
              (uint8_t(dataBytes[v.pos + len]) & 192) == 128 &&
              !(len < (lead < 128   ? 1u
                       : lead < 224 ? 2u
                       : lead < 240 ? 3u
                                    : 4u)))
            continue;
          // A shared left extension dominates this phrase as a discovery
          // candidate.
          if (len < limit && v.pos && horizon[v.pos - 1] != 1) {
            bool diverse = false;
            for (Id j = a + 1; j <= i; ++j) {
              Id q = pos[j];
              if (!q || horizon[q - 1] == 1 ||
                  dataBytes[q - 1] != dataBytes[v.pos - 1]) {
                diverse = true;
                break;
              }
            }
            if (!diverse)
              continue;
          }
          push(heap, v, k);
        }
        if (common >= 2 && (stack.empty() || stack.back().second < common))
          stack.push_back({lo, common});
      }
#else
      buckets.scan(first, stop);
#endif
    }
#pragma omp critical
    {
      while (!local.empty()) {
        push(pool, local.top(), k);
        local.pop();
      }
    }
  }
  }
  vector<Candidate> result;
  while (!pool.empty()) {
    result.push_back(pool.top());
    pool.pop();
  }
  return result;
}
// For K=1 a length-l word occurring r times without overlap saves r*(l-1).
// Positions of each byte prefix form one contiguous sorted-suffix interval.
template <class U> string bestSingle(Id limit) {
  vector<U> reach(dataBytes.size());
  vector<Id> offsets(65537);
  for (size_t r = 1; r < recordEnds.size(); ++r) {
    for (Id i = recordEnds[r - 1]; i < recordEnds[r]; ++i) {
      reach[i] = min(limit, recordEnds[r] - i);
      if (reach[i] >= 2)
        ++offsets[1 + (uint8_t(dataBytes[i]) << 8) + uint8_t(dataBytes[i + 1])];
    }
  }
  partial_sum(offsets.begin(), offsets.end(), offsets.begin());
  auto cursor = offsets;
  vector<Id> positions(offsets.back());
  for (Id i = 0; i < reach.size(); ++i)
    if (reach[i] >= 2)
      positions[cursor[(uint8_t(dataBytes[i]) << 8) +
                       uint8_t(dataBytes[i + 1])]++] = i;
  Wide best = 0;
  string word;
  vector<Id> start(limit + 1), locations;
  for (Id bin = 0; bin < 65536; ++bin) {
    Id a = offsets[bin], b = offsets[bin + 1];
    if (a == b)
      continue;
    sort(positions.begin() + a, positions.begin() + b, [&](Id p, Id q) {
      int c = memcmp(dataBytes.data() + p + 2, dataBytes.data() + q + 2,
                     min(reach[p], reach[q]) - 2);
      return c ? c < 0 : reach[p] < reach[q];
    });
    Id previous = 1;
    for (Id h = a; h < b; ++h) {
      Id p = positions[h], n = reach[p], common = 1;
      if (h + 1 < b) {
        Id q = positions[h + 1];
        common = 2;
        while (common < min(reach[p], reach[q]) &&
               dataBytes[p + common] == dataBytes[q + common])
          ++common;
      }
      for (Id l = previous + 1; l <= n; ++l)
        start[l] = h;
      for (Id l = n; l > common; --l) {
        Id first = start[l];
        if (Wide(h + 1 - first) * (l - 1) <= best)
          continue;
        locations.assign(positions.begin() + first, positions.begin() + h + 1);
        sort(locations.begin(), locations.end());
        Id end = 0;
        Wide r = 0;
        for (Id location : locations)
          if (location >= end) {
            ++r;
            end = location + l;
          }
        if (r * (l - 1) > best) {
          best = r * (l - 1);
          word = dataBytes.substr(p, l);
        }
      }
      previous = common;
    }
  }
  return word;
}
int train(int argc, char **argv) {
  if (argc != 4 && argc != 5) {
    cerr << "Usage: train RECORDS EXTRA_BUDGET VOCAB [MAX_BYTES]\n";
    return 2;
  }
  size_t k = stoull(argv[2]);
  auto lengthArg = argc == 5 ? stoull(argv[4]) : 24;
  if (lengthArg > INT32_MAX)
    return 2;
  Id l = lengthArg;
  if (!l || k > UINT32_MAX / 2 - 256)
    return 2;
  ifstream f(argv[1], ios::binary);
  if (!f)
    return 2;
  f.seekg(0, ios::end);
  dataBytes.reserve(f.tellg());
  f.seekg(0);
  Id n, maxdoc = 0;
  while (f.read((char *)&n, 4)) {
    size_t at = dataBytes.size();
    if (at + n > INT32_MAX)
      return 2;
    dataBytes.resize(at + n);
    if (!f.read(dataBytes.data() + at, n))
      return 2;
    utf8 = utf8 && validUtf8(string_view(dataBytes.data() + at, n));
    recordEnds.push_back(dataBytes.size());
    maxdoc = max(maxdoc, n);
  }
  if (!f.eof() || f.gcount())
    return 2;
  l = min(l, maxdoc);
  vector<string> words;
  for (Id i = 0; i < 256; i++)
    words.emplace_back(1, char(i));
  if (k == 1 && l >= 2) {
    string w = l <= 255 ? bestSingle<uint8_t>(l) : bestSingle<Id>(l);
    if (!w.empty())
      words.push_back(move(w));
  } else if (k && l >= 2) {
    auto candidates = l <= 255 ? collect<uint8_t>(k, l) : collect<Id>(k, l);
    for (auto c : candidates)
      words.push_back(dataBytes.substr(c.pos, c.len));
    stable_sort(words.begin() + 256, words.end(), [](auto &a, auto &b) {
      return a.size() != b.size() ? a.size() < b.size() : a < b;
    });
    words.erase(unique(words.begin() + 256, words.end()), words.end());
    if (words.size() > 256 + k) {
      if (words.size() <= UINT16_MAX)
        Graph<uint16_t>(words).prune(words, k);
      else
        Graph<Id>(words).prune(words, k);
    }
  }
  // Bootstrap once, on the final ID ordering and before counts exist.
  vector<uint64_t> counts(words.size());
  if (words.size() == 256) {
    for (unsigned char byte : dataBytes)
      ++counts[byte];
  } else {
    Encoder neutral(words);
    for (size_t d = 1; d < recordEnds.size(); ++d) {
      size_t start = recordEnds[d - 1], length = recordEnds[d] - start;
      neutral.countTrainingRow(string_view(dataBytes.data() + start, length), counts);
    }
  }
  string temp = string(argv[3]) + ".tmp.XXXXXX";
  int fd = mkstemp(temp.data());
  if (fd < 0)
    return 2;
  close(fd);
  ofstream out(temp, ios::binary);
  for (size_t i = 256; i < words.size(); ++i) {
    Id len = words[i].size();
    out.write((char *)&len, 4);
    out.write(words[i].data(), len);
  }
  const uint32_t sentinel = 0;
  out.write(reinterpret_cast<const char *>(&sentinel), sizeof(sentinel));
  out.write("MPF1", 4);
  out.write(reinterpret_cast<const char *>(counts.data()), counts.size() * sizeof(uint64_t));
  out.close();
  if (out && !rename(temp.c_str(), argv[3]))
    return 0;
  remove(temp.c_str());
  return 2;
}

int main(int argc, char **argv) {
  struct rlimit cap;
  if (getrlimit(RLIMIT_AS, &cap))
    return 2;
  cap.rlim_cur = min<rlim_t>(cap.rlim_cur, 100000000);
  if (setrlimit(RLIMIT_AS, &cap))
    return 2;
  try {
    return train(argc, argv);
  } catch (const std::exception &e) {
    cerr << "Training failed under the 100 MB cap: " << e.what() << "\n";
    return 2;
  }
}
