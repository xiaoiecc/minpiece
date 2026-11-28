#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

using namespace std;
int main(int argc, char **argv) {
  if (argc != 4)
    return 2;
  ifstream vocabulary(argv[1], ios::binary), ids(argv[2], ios::binary);
  ofstream output(argv[3], ios::binary);
  if (!vocabulary || !ids || !output)
    return 2;
  vector<string> pieces;
  for (int i = 0; i < 256; ++i)
    pieces.emplace_back(1, char(i));
  uint32_t n;
  while (vocabulary.read(reinterpret_cast<char *>(&n), 4)) {
    if (n < 2)
      throw runtime_error("invalid vocabulary");
    string piece(n, 0);
    if (!vocabulary.read(piece.data(), n))
      throw runtime_error("truncated vocabulary");
    pieces.push_back(move(piece));
  }
  const auto start = chrono::steady_clock::now();
  uint64_t bytes = 0;
  while (ids.read(reinterpret_cast<char *>(&n), 4)) {
    const auto header = output.tellp();
    uint32_t length = 0;
    output.write(reinterpret_cast<char *>(&length), 4);
    for (uint32_t j = 0; j < n; ++j) {
      uint32_t id;
      if (!ids.read(reinterpret_cast<char *>(&id), 4) || id >= pieces.size())
        throw runtime_error("invalid token stream");
      const auto &p = pieces[id];
      if (p.size() > UINT32_MAX - length)
        throw runtime_error("record too long");
      length += p.size();
      output.write(p.data(), p.size());
    }
    auto end = output.tellp();
    output.seekp(header);
    output.write(reinterpret_cast<char *>(&length), 4);
    output.seekp(end);
    if (!output)
      throw runtime_error("write failed");
    bytes += length;
  }
  if (!ids.eof() || ids.gcount() || !vocabulary.eof() || vocabulary.gcount())
    return 2;
  rusage rss{};
  getrusage(RUSAGE_SELF, &rss);
  cout << bytes << " bytes "
       << chrono::duration<double>(chrono::steady_clock::now() - start).count()
       << " seconds " << rss.ru_maxrss << " KiB RSS\n";
}
