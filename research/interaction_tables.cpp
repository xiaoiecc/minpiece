// Compile exact token-count factors for a fixed core and optional pieces.
// The TSV is an independent input to the exact solvers; bytes in manifests use
// hex.
#include "../matcher.hpp"
#include "../vocabulary.hpp"
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
using Mask = uint64_t;

template <class F> void records(const string &path, F consume) {
  ifstream f(path, ios::binary);
  if (!f)
    throw runtime_error("cannot open records");
  Id n;
  string row;
  while (f.read(reinterpret_cast<char *>(&n), 4)) {
    row.resize(n);
    if (!f.read(row.data(), n))
      throw runtime_error("truncated record");
    consume(row);
  }
  if (!f.eof() || f.gcount())
    throw runtime_error("truncated record length");
}
string hexword(const string &w) {
  ostringstream out;
  out << hex << setfill('0');
  for (unsigned char c : w)
    out << setw(2) << int(c);
  return out.str();
}
struct Edge {
  Id start, variable;
};

static void write_counted_model(const char *basePath, const char *corpus,
                                const char *scopePath, const string &selected,
                                const char *dest) {
  ifstream in(basePath, ios::binary);
  vector<string> words;
  vector<uint64_t> counts;
  if (!in || !readVocabulary(in, words, counts))
    throw runtime_error("cannot read model");
  set<string> vocabulary(words.begin() + 256, words.end());
  ifstream scope(scopePath);
  string kind, code;
  if (!scope)
    throw runtime_error("cannot read manifest");
  int i = 0;
  while (scope >> kind >> code) {
    if (code.size() % 2 || (kind != "old" && kind != "new"))
      throw runtime_error("bad manifest");
    string w;
    for (size_t j = 0; j < code.size(); j += 2)
      w.push_back(char(stoul(code.substr(j, 2), nullptr, 16)));
    if (kind == "old" && !vocabulary.count(w))
      throw runtime_error("old token missing");
    if (size_t(i) < selected.size() && selected[i] == '1')
      vocabulary.insert(w);
    else
      vocabulary.erase(w);
    ++i;
  }
  if (selected.size() != size_t(i) ||
      selected.find_first_not_of("01") != string::npos)
    throw runtime_error("invalid selection bitmap");
  words.resize(256);
  words.insert(words.end(), vocabulary.begin(), vocabulary.end());
  sort(words.begin() + 256, words.end(), [](const string &a, const string &b) {
    return a.size() != b.size() ? a.size() < b.size() : a < b;
  });
  counts.assign(words.size(), 0);
  Encoder enc(words);
  records(corpus,
          [&](const string &row) { enc.countTrainingRow(row, counts); });
  ofstream out(dest, ios::binary);
  for (size_t j = 256; j < words.size(); ++j) {
    Id len = words[j].size();
    out.write(reinterpret_cast<const char *>(&len), 4);
    out.write(words[j].data(), len);
  }
  Id stop = 0;
  out.write(reinterpret_cast<const char *>(&stop), 4);
  out.write("MPF1", 4);
  out.write(reinterpret_cast<const char *>(counts.data()), counts.size() * 8);
  out.close();
  if (!out)
    throw runtime_error("model write failed");
}

int main(int argc, char **argv) {
  try {
    if (argc == 7 && string(argv[1]) == "--apply") {
      write_counted_model(argv[2], argv[3], argv[4], argv[5], argv[6]);
      return 0;
    }
    if (argc != 7)
      throw runtime_error("usage: tables model records switches_per_side L "
                          "manifest.tsv factors.tsv");
    int budget = stoi(argv[3]), limit = stoi(argv[4]);
    vector<string> words;
    vector<Id> bits;
    ofstream manifest(argv[5]);
    if (string(argv[1]) == "--all") {
      if (limit < 1 || budget < 0)
        throw runtime_error("invalid K or L");
      set<string> pool;
      records(argv[2], [&](const string &row) {
        for (size_t i = 0; i < row.size(); ++i)
          for (size_t len = 2; len <= size_t(limit) && len <= row.size() - i;
               ++len) {
            pool.insert(row.substr(i, len));
          }
      });
      for (unsigned i = 0; i < 256; ++i)
        words.emplace_back(1, char(i));
      bits.resize(256);
      for (const string &w : pool) {
        manifest << "new\t" << hexword(w) << '\n';
        bits.push_back(words.size() - 255);
        words.push_back(w);
      }
      budget = min(budget, int(pool.size()));
    } else {
      ifstream in(argv[1], ios::binary);
      vector<uint64_t> counts;
      if (!readVocabulary(in, words, counts) || counts.empty())
        throw runtime_error("counted model required");
      int side = budget;
      if (side < 1 || words.size() < 256 + size_t(side) || limit < 2)
        throw runtime_error("invalid scope");
      for (auto &w : words)
        if (w.size() > size_t(limit))
          throw runtime_error("base model exceeds L");
      vector<Id> drop(words.size() - 256);
      iota(drop.begin(), drop.end(), 256);
      sort(drop.begin(), drop.end(),
           [&](Id i, Id j) { return tie(counts[i], i) < tie(counts[j], j); });
      drop.resize(side);
      bits.resize(words.size());
      for (int i = 0; i < side; ++i) {
        bits[drop[i]] = 1 + i;
        manifest << "old\t" << hexword(words[drop[i]]) << '\n';
      }
      // Propose adjacent pairs from the base model; the shortlist is heuristic.
      // Its scores are never used by the exact optimizer.
      vector<pair<Id, Mask>> scored;
      {
        vector<Mask> pairs;
        Encoder base(words, counts);
        records(argv[2], [&](const string &row) {
          base.encode(row, true);
          for (size_t j = 1; j < base.ids.size(); ++j) {
            Id a = base.ids[j - 1], b = base.ids[j];
            if (size_t(base.length[a]) + base.length[b] <= size_t(limit))
              pairs.push_back((Mask(a) << 32) | b);
          }
        });
        sort(pairs.begin(), pairs.end());
        for (size_t i = 0; i < pairs.size();) {
          size_t j = i + 1;
          while (j < pairs.size() && pairs[j] == pairs[i])
            ++j;
          scored.emplace_back(j - i, pairs[i]);
          i = j;
        }
      }
      sort(scored.begin(), scored.end(), [](auto a, auto b) {
        return a.first != b.first ? a.first > b.first : a.second < b.second;
      });
      set<string> known(words.begin() + 256, words.end());
      for (auto candidate : scored) {
        Mask key = candidate.second;
        string w = words[key >> 32] + words[Id(key)];
        if (!known.insert(w).second)
          continue;

        manifest << "new\t" << hexword(w) << '\n';
        words.push_back(w);
        if (words.size() == bits.size() + side)
          break;
      }
      const size_t added = words.size() - bits.size();
      for (size_t t = 0; t < added; ++t)
        bits.push_back(1 + side + t);

      vector<pair<Id, Mask>>().swap(scored);
    }
    manifest.close();
    Encoder trie(words);
    using Costs = vector<int64_t>;
    map<vector<Id>, Costs> factors;
    uint64_t chunks = 0, coupled = 0;
    unsigned peak = 0;
    vector<Edge> edges;
    vector<Id> end, reach, dp;
    vector<Id> scope;
    vector<Id> localBit(1 + words.size());
    records(argv[2], [&](const string &row) {
      const Id n = row.size();
      end.assign(n + 1, 0);
      reach.assign(n, 0);
      edges.clear();
      Id state = 0;
      for (Id j = 1; j <= n; ++j) {
        auto c = uint8_t(row[j - 1]);
        Id t;
        while (!(t = trie.step(state, c)) && state)
          state = trie.states[state].fail;
        state = t;
        for (Id hit = trie.states[t].token ? t : trie.states[t].output; hit;
             hit = trie.states[hit].output) {
          Id id = trie.states[hit].token, i = j - trie.length[id];
          edges.push_back({i, bits[id]});
          reach[i] = max(reach[i], j);
        }
        end[j] = edges.size();
      }
      dp.resize(n + 1);
      // If a cut is crossed by no union-vocabulary edge, all assignments split
      // there.
      for (Id a = 0; a < n;) {
        Id b = a + 1;
        for (Id i = a; i < b; ++i)
          b = max(b, reach[i]);
        scope.clear();
        for (Id e = end[a]; e < end[b]; ++e) {
          Id v = edges[e].variable;
          if (v && !localBit[v]) {
            localBit[v] = 1;
            scope.push_back(v);
          }
        }
        unsigned r = scope.size();
        peak = max(peak, r);
        ++chunks;
        coupled += r > 1;
        if (r > 20)
          throw runtime_error(
              "local table exceeds experimental width bound (20)");
        sort(scope.begin(), scope.end());
        for (unsigned i = 0; i < r; ++i)
          localBit[scope[i]] = Id(1) << i;
        for (Id e = end[a]; e < end[b]; ++e)
          edges[e].variable = localBit[edges[e].variable];
        for (Id v : scope)
          localBit[v] = 0;
        auto &totals = factors[scope];
        if (totals.empty())
          totals.resize(size_t(1) << r);
        for (size_t m = 0; m < totals.size(); ++m) {
          dp[a] = 0;
          for (Id j = a + 1; j <= b; ++j) {
            Id best = dp[j - 1] + 1;
            for (Id e = end[j - 1]; e < end[j]; ++e) {
              const auto &x = edges[e];
              if (!x.variable || (x.variable & m))
                best = min(best, dp[x.start] + 1);
            }
            dp[j] = best;
          }
          totals[m] += dp[b];
        }
        a = b;
      }
    });
    ofstream out(argv[6]);
    out << count_if(bits.begin(), bits.end(), [](Mask b) { return b != 0; })
        << " " << budget << '\n';
    for (auto &[scope, values] : factors) {
      if (scope.empty())
        out << "-";
      for (size_t j = 0; j < scope.size(); ++j) {
        if (j)
          out << ",";
        out << scope[j] - 1;
      }
      for (auto v : values)
        out << " " << v;
      out << '\n';
    }
    out.close();
    if (!out || !manifest)
      throw runtime_error("writing tables failed");
    cerr << "scopes=" << factors.size() << " chunks=" << chunks
         << " multi_switch_chunks=" << coupled << " max_width=" << peak << "\n";
  } catch (const exception &e) {
    cerr << e.what() << "\n";
    return 1;
  }
}
