#pragma once
#include <cstdint>
#include <istream>
#include <string>
#include <vector>

// The native corpus, vocabulary and ID formats target little-endian hosts.
// Legacy vocabularies end immediately after their last piece.
inline bool readVocabulary(std::istream &in, std::vector<std::string> &words,
                           std::vector<uint64_t> &counts) {
  words.clear();
  counts.clear();
  for (unsigned i = 0; i < 256; ++i)
    words.emplace_back(1, char(i));
  uint32_t n;
  while (in.read(reinterpret_cast<char *>(&n), sizeof(n))) {
    if (!n) {
      char magic[4];
      if (!in.read(magic, sizeof(magic)) || std::string(magic, 4) != "MPF1")
        return false;
      counts.resize(words.size());
      if (!in.read(reinterpret_cast<char *>(counts.data()),
                   counts.size() * sizeof(uint64_t)))
        return false;
      return in.peek() == std::istream::traits_type::eof() && !in.bad();
    }
    if (n < 2)
      return false;
    std::string piece(n, '\0');
    if (!in.read(piece.data(), n))
      return false;
    words.push_back(std::move(piece));
  }
  return in.eof() && !in.bad() && !in.gcount();
}
