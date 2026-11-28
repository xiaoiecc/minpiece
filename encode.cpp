#include "matcher.hpp"
int main(int argc, char **argv) {
  if (argc != 5)
    return 2;
  string mode = argv[3];
  if (mode != "blocks" && mode != "count")
    return 2;
  ifstream vocabulary(argv[1], ios::binary);
  if (!vocabulary)
    return 2;
  vector<string> words;
  for (int i = 0; i < 256; ++i)
    words.emplace_back(1, char(i));
  Id l;
  while (vocabulary.read((char *)&l, 4)) {
    if (l < 2)
      return 2;
    string w(l, 0);
    if (!vocabulary.read(w.data(), l))
      return 2;
    words.push_back(move(w));
  }
  if (!vocabulary.eof() || vocabulary.gcount())
    return 2;
  Encoder encoder(words);
  vector<string>().swap(words);
  ifstream in(argv[2], ios::binary);
  if (!in)
    return 2;
  bool trace = mode == "blocks";
  ofstream out;
  if (trace) {
    out.open(argv[4], ios::binary);
    if (!out)
      return 2;
  }
  uint64_t tokens = 0, bytes = 0;
  Id n;
  string record;
  auto start = chrono::steady_clock::now();
  while (in.read((char *)&n, 4)) {
    record.resize(n);
    if (!in.read(record.data(), n))
      return 2;
    Id total = encoder.encode(record, trace);
    tokens += total;
    bytes += n;
    if (trace) {
      out.write((char *)&total, 4);
      out.write((char *)encoder.ids.data(), size_t(total) * 4);
      if (!out)
        return 2;
    }
  }
  if (!in.eof() || in.gcount())
    return 2;
  rusage r{};
  getrusage(RUSAGE_SELF, &r);
  cout << bytes << " bytes " << tokens << " tokens "
       << chrono::duration<double>(chrono::steady_clock::now() - start).count()
       << " seconds " << r.ru_maxrss << " KiB RSS\n";
}
