// Compare every decision of the sparse exchange pass to whole-corpus re-encoding.
#define main minpiece_cli_main
#include "../train.cpp"
#undef main
#include <cassert>
#include <random>

void checkExchanges(const vector<string> &rows, uint32_t seed) {
  dataBytes.clear();
  recordEnds.assign(1, 0);
  utf8 = true;
  for (const auto &row : rows) {
    dataBytes += row;
    recordEnds.push_back(dataBytes.size());
    utf8 = utf8 && validUtf8(row);
  }
  vector<string> words;
  for (Id i = 0; i < 256; ++i) words.emplace_back(1, char(i));
  for (const auto &row : rows) {
    for (size_t p = 0; p < row.size(); ++p) {
      if (utf8 && !Graph<Id>::startByte(row[p])) continue;
      for (size_t l = 2; l <= 7 && p + l <= row.size(); ++l)
        words.push_back(row.substr(p, l));
    }
  }
  auto less = [](const string &a, const string &b) {
    return a.size() != b.size() ? a.size() < b.size() : a < b;
  };
  sort(words.begin() + 256, words.end(), less);
  words.erase(unique(words.begin() + 256, words.end()), words.end());
  Graph<uint16_t> graph(words);
  Encoder reference(words);
  auto fullCount = [&] {
    int64_t count = 0;
    for (const auto &row : rows) count += reference.encode(row, false);
    return count;
  };
  vector<Id> ids(words.size() - 256);
  iota(ids.begin(), ids.end(), 256);
  mt19937 rng(seed);
  for (int trial = 0; trial < 80; ++trial) {
    shuffle(ids.begin(), ids.end(), rng);
    size_t width = 1 + rng() % (ids.size() / 2);
    vector<Id> add(ids.begin(), ids.begin() + width);
    vector<Id> drop(ids.begin() + width, ids.begin() + 2 * width);
    for (Id w : ids) reference.live[w] = rng() % 2;
    for (Id w : add) reference.live[w] = 0;
    for (Id w : drop) reference.live[w] = 1;
    graph.trie.live = reference.live;
    int64_t before = fullCount(), current = before;
    size_t accepted = 0;
    for (size_t k = 0; k < width; ++k) {
      reference.live[add[k]] = 1;
      reference.live[drop[k]] = 0;
      int64_t after = fullCount();
      if (after < current) { ++accepted; current = after; }
      else { reference.live[add[k]] = 0; reference.live[drop[k]] = 1; }
    }
    auto result = graph.settle(add, drop, width);
    assert(result.accepted == accepted && result.saved == before - current);
    assert(graph.trie.live == reference.live);
  }
}

int main() {
  checkExchanges({"", "中国中🧪ab中中国", "a🧪中国 a中中国", "", "国🧪国", "中中国"}, 11);
  checkExchanges({"abcabacabad", "abcaaaaabb", "aaaabbb", "", "cada"}, 19);
  checkExchanges({string("\0\xff\x80\0", 4), string("\xff\0\x80\0\xff\xff", 6), "abcabc", ""}, 31);
  puts("240 exchange neighborhoods matched whole-corpus bytewise decisions");
}
