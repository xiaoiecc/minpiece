// A bucket contains suffixes with the same first two bytes. Its prefix tree
// can be searched without sorting the suffixes. Separate the terminal key
// from all 256 byte values so that NUL bytes and record ends stay distinct.
template <class U> struct PrefixBuckets {
  const vector<U> &horizon;
  vector<Id> &positions;
  Heap &heap;
  size_t capacity;
  Id limit;
  struct Range { Id lo, hi, depth; };
  vector<Range> pending;
  vector<Id> buffer;

  unsigned key(Id position, Id depth) const {
    return horizon[position] == depth ? 0 : 1u + uint8_t(dataBytes[position + depth]);
  }

  bool eligible(Id lo, Id hi, Candidate v) const {
    if (heap.size() == capacity && !Better{}(v, heap.top()))
      return false;
    Id p = v.pos;
    if (utf8 && horizon[p] > v.len && (uint8_t(dataBytes[p + v.len]) & 192) == 128) {
      uint8_t lead = dataBytes[p];
      Id firstChar = lead < 128 ? 1 : lead < 224 ? 2 : lead < 240 ? 3 : 4;
      if (v.len >= firstChar) return false;
    }
    if (v.len == limit || !p || horizon[p - 1] == 1) return true;
    for (Id j = lo; j < hi; ++j) {
      Id q = positions[j];
      if (!q || horizon[q - 1] == 1 || dataBytes[q - 1] != dataBytes[p - 1])
        return true;
    }
    return false;
  }

  void scan(Id lo, Id hi) {
    pending.push_back({lo, hi, 2});
    while (!pending.empty()) {
      auto [a, b, depth] = pending.back();
      pending.pop_back();
      if (b - a < 2 || (heap.size() == capacity && b - a < heap.top().count))
        continue;
      // Collapse a chain of common bytes to the first branching or terminal node.
      bool terminal = false;
      for (;;) {
        unsigned first = key(positions[a], depth);
        Id t = a + 1;
        while (t < b && key(positions[t], depth) == first) ++t;
        if (t < b) break;
        if (first == 0) { terminal = true; break; }
        ++depth;
      }
      Id representative = *min_element(positions.begin() + a, positions.begin() + b);
      Candidate v{representative, depth, b - a};
      if (eligible(a, b, v)) push(heap, v, capacity);
      if (terminal || (heap.size() == capacity && b - a <= heap.top().count))
        continue;
      array<Id, 257> ends{};
      for (Id j = a; j < b; ++j) ++ends[key(positions[j], depth)];
      Id offset = 0;
      for (auto &value : ends) {
        Id count = value;
        value = offset;
        offset += count;
      }
      buffer.resize(b - a);
      for (Id j = a; j < b; ++j) {
        Id p = positions[j];
        buffer[ends[key(p, depth)]++] = p;
      }
      copy(buffer.begin(), buffer.end(), positions.begin() + a);
      for (unsigned c = 256; c; --c)
        if (ends[c] - ends[c - 1] >= 2)
          pending.push_back({a + ends[c - 1], a + ends[c], depth + 1});
    }
  }
};
