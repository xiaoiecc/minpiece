// We minimize cost relative to encoding every byte separately. Fallback then
// has cost zero and using w saves |w|-1, including for incomplete UTF-8 words.
template <class W> struct Graph {
  vector<W> endpoint, shorter;
  vector<Id> length, bytes, ends{0};
  Encoder trie;
  static bool startByte(unsigned char c) { return (c & 192) != 128; }

  explicit Graph(const vector<string> &words)
      : shorter(words.size()), length(words.size()), trie(vector<string>(256)) {
    for (const auto &word : words) bytes.push_back(word.size());
    for (size_t d = 1; d < recordEnds.size(); ++d) {
      Id a = recordEnds[d - 1], b = recordEnds[d];
      Id units = utf8 ? count_if(dataBytes.begin() + a, dataBytes.begin() + b, startByte)
                      : b - a;
      ends.push_back(ends.back() + units);
    }
    endpoint.resize(ends.back());
    // Keep just one longest matching prefix per legal start. Reversing each
    // record lets prefix links act like the usual suffix links of the matcher.
    {
      vector<string> reversed = words;
      for (Id w = 256; w < words.size(); ++w) {
        length[w] = utf8 ? count_if(words[w].begin(), words[w].end(), startByte)
                         : bytes[w];
        reverse(reversed[w].begin(), reversed[w].end());
      }
      Encoder rev(reversed);
      vector<string>().swap(reversed);
      for (const auto &node : rev.states)
        if (node.token) shorter[node.token] = rev.states[node.output].token;
#pragma omp parallel for schedule(dynamic, 128)
      for (size_t d = 1; d < ends.size(); ++d) {
        Id state = 0, pos = ends[d - 1];
        for (Id i = recordEnds[d]; i > recordEnds[d - 1];) {
          uint8_t c = dataBytes[--i];
          Id t;
          while (!(t = rev.step(state, c)) && state) state = rev.states[state].fail;
          state = t;
          if (!utf8 || startByte(c))
            endpoint[pos++] = rev.states[t].token ? rev.states[t].token
                                                  : rev.states[rev.states[t].output].token;
        }
      }
    }
    trie = Encoder(words);
  }

  struct ExchangeResult {
    size_t accepted = 0;
    int64_t saved = 0;
  };

  ExchangeResult settle(const vector<Id> &add, const vector<Id> &drop,
                        size_t width) {
    vector<Id> pairOf(shorter.size(), UINT32_MAX);
    for (Id k = 0; k < width; ++k)
      pairOf[drop[k]] = pairOf[add[k]] = k;
    vector<W> head(shorter.size()), tail(shorter.size());
    for (Id w = 256; w < head.size(); ++w) {
      tail[w] = head[shorter[w]];
      head[w] = (pairOf[w] != UINT32_MAX || trie.live[w]) ? w : tail[w];
    }
    vector<int> dp;
    auto evaluate = [&](Id begin, Id end) {
      dp.resize(end - begin + 1);
      dp[0] = 0;
      for (Id p = begin; p < end; ++p) {
        int best = dp[p - begin];
        for (W w = head[endpoint[p]]; w; w = tail[w])
          if (trie.live[w])
            best = min(best, dp[p + 1 - begin - length[w]] + 1 - int(bytes[w]));
        dp[p + 1 - begin] = best;
      }
      return dp[end - begin];
    };
    auto setPair = [&](Id k, bool take) {
      trie.live[drop[k]] = !take;
      trie.live[add[k]] = take;
    };
    struct Span { Id begin, end; int cost; };
    vector<Span> spans;
    vector<vector<Id>> touched(width);
    vector<int64_t> unary(width);
    vector<Id> seen(width, UINT32_MAX), pairs;
    for (size_t d = 1; d < ends.size(); ++d) {
      for (Id end = ends[d]; end > ends[d - 1];) {
        Id begin = end - 1;
        pairs.clear();
        for (Id p = end; p > begin; --p) {
          W h = head[endpoint[p - 1]];
          if (!h) continue;
          begin = min(begin, p - length[h]);
          for (W w = h; w; w = tail[w]) {
            Id k = pairOf[w];
            if (k != UINT32_MAX && seen[k] != end) {
              seen[k] = end;
              pairs.push_back(k);
            }
          }
        }
        if (pairs.size() == 1) {
          Id k = pairs.front();
          int before = evaluate(begin, end);
          setPair(k, true);
          unary[k] += evaluate(begin, end) - before;
          setPair(k, false);
        } else if (!pairs.empty()) {
          for (Id k : pairs)
            touched[k].push_back(spans.size());
          spans.push_back({begin, end, evaluate(begin, end)});
        }
        end = begin;
      }
    }
    ExchangeResult result;
    vector<int> prices;
    for (Id k = 0; k < width; ++k) {
      setPair(k, true);
      prices.clear();
      int64_t change = unary[k];
      for (Id i : touched[k]) {
        const auto &span = spans[i];
        int cost = evaluate(span.begin, span.end);
        prices.push_back(cost);
        change += cost - span.cost;
      }
      if (change < 0) {
        ++result.accepted;
        result.saved -= change;
        for (size_t i = 0; i < prices.size(); ++i)
          spans[touched[k][i]].cost = prices[i];
      } else {
        setPair(k, false);
      }
    }
    return result;
  }
  void prune(vector<string> &words, size_t budget) {
    size_t live = words.size() - 256;
    vector<W> first(words.size()), next(words.size());
    size_t swapLimit = budget;
    int64_t lastSaved = 0;
    while (true) {
      bool exchange = live == budget;
      if (exchange && !trie.states.empty()) {
        // Exchanges use the compiled record index. Release the spelling trie.
        vector<State>().swap(trie.states);
        vector<Id>().swap(trie.target);
      }
      bool coarse = live == words.size() - 256;
      for (Id i = 256; i < words.size(); ++i) {
        next[i] = first[shorter[i]];
        first[i] = trie.live[i] ? i : next[i];
      }
      vector<Wide> use(words.size()), loss(words.size()),
          gain(exchange ? words.size() : 0);
#pragma omp parallel
      {
        vector<Wide> uses(words.size()), credit(words.size()),
            gains(gain.size());
        vector<int> front, back;
        vector<Id> chosen, cutIndex, owners, cuts, penalty;
#pragma omp for schedule(dynamic, 128)
        for (size_t d = 1; d < ends.size(); ++d) {
          Id base = ends[d - 1], n = ends[d] - base;
          // Prefix costs on reversed units, relative to byte fallback.
          front.resize(n + 1);
          chosen.resize(n + 1);
          front[0] = 0;
          for (Id j = 1; j <= n; ++j) {
            int best = front[j - 1];
            Id id = 0;
            for (W w = first[endpoint[base + j - 1]]; w; w = next[w]) {
              int v = front[j - length[w]] + 1 - int(bytes[w]);
              if (v < best || (v == best && w < id)) {
                best = v;
                id = w;
              }
            }
            front[j] = best;
            chosen[j] = id;
          }
          cuts.clear();
          owners.clear();
          penalty.clear();
          for (Id j = n; j;) {
            Id w = chosen[j];
            if (!w) {
              --j;
              continue;
            }
            cuts.push_back(j - 1);
            owners.push_back(w);
            penalty.push_back(bytes[w] - 1);
            ++uses[w];
            j -= length[w];
          }
          if (coarse || (cuts.empty() && !exchange))
            continue;
          reverse(cuts.begin(), cuts.end());
          reverse(owners.begin(), owners.end());
          reverse(penalty.begin(), penalty.end());
          cutIndex.assign(n + 1, 0);
          for (auto c : cuts)
            cutIndex[c + 1] = 1;
          partial_sum(cutIndex.begin(), cutIndex.end(), cutIndex.begin());
          // Any replacement path crosses the chosen cut. Price each alternative
          // crossing edge by its best prefix plus this edge plus its best
          // suffix.
          back.assign(n + 1, 0);
          back[n] = 0;
          for (Id j = n; j; --j) {
            int step = back[j];
            back[j - 1] = min(back[j - 1], step);
            if (exchange) {
              for (W w = endpoint[base + j - 1]; w; w = shorter[w]) {
                if (trie.live[w])
                  continue;
                int alternate = front[j - length[w]] + step + 1 - int(bytes[w]);
                if (alternate < front[n])
                  gains[w] += front[n] - alternate;
              }
            }
            Id hi = cutIndex[j];
            if (cutIndex[j - 1] != hi)
              penalty[hi - 1] =
                  min(penalty[hi - 1], Id(front[j - 1] + step - front[n]));
            for (W w = first[endpoint[base + j - 1]]; w; w = next[w]) {
              Id i = j - length[w];
              int altStep = step + 1 - int(bytes[w]);
              back[i] = min(back[i], altStep);
              Id delta = front[i] + altStep - front[n];
              for (Id a = cutIndex[i]; a < hi; ++a)
                if (cuts[a] + 1 != j || owners[a] != w)
                  penalty[a] = min(penalty[a], delta);
            }
          }
          for (size_t j = 0; j < cuts.size(); ++j)
            credit[owners[j]] += penalty[j];
        }
#pragma omp critical
        for (Id i = 256; i < words.size(); ++i) {
          if (exchange)
            gain[i] += gains[i];
          use[i] += uses[i];
          loss[i] += credit[i];
        }
      }
      if (exchange) {
        vector<Id> add, drop;
        for (Id i = 256; i < words.size(); ++i) {
          if (trie.live[i])
            drop.push_back(i);
          else if (gain[i])
            add.push_back(i);
        }
        sort(add.begin(), add.end(), [&](Id a, Id b) {
          return gain[a] != gain[b] ? gain[a] > gain[b] : a < b;
        });
        sort(drop.begin(), drop.end(), [&](Id a, Id b) {
          return tie(loss[a], use[a], a) < tie(loss[b], use[b], b);
        });
        size_t width = 0;
        while (width < min({swapLimit, add.size(), drop.size()}) &&
               gain[add[width]] > loss[drop[width]])
          ++width;
        if (!width) break;
        vector<Wide>().swap(gain);
        vector<Wide>().swap(use);
        vector<Wide>().swap(loss);
        auto result = settle(add, drop, width);
        swapLimit = result.accepted / 2;
        // Extrapolate the remaining savings at the last observed decay rate.
        // This is a time/quality stopping heuristic, not an optimality bound.
        if (!swapLimit || (result.saved < lastSaved &&
            double(result.saved) * result.saved <= double(budget) * (lastSaved - result.saved)))
          break;
        lastSaved = result.saved;
        continue;
      }
      if (coarse) {
        for (Id w = 256; w < words.size(); ++w)
          if (use[w]) loss[w] = use[w] * (trie.encode(words[w], false, w) - 1);
      }
      // The per-occurrence detour is exact; its sum is a heuristic for deleting
      // a vocabulary entry everywhere. Recompute paths after each pruning
      // batch.
      using Item = tuple<Wide, Wide, Id>;
      vector<Item> items;
      items.reserve(live);
      size_t active = 0;
      for (Id i = 256; i < words.size(); ++i)
        if (trie.live[i]) {
          items.emplace_back(loss[i], use[i], i);
          active += use[i] > 0;
        }
      priority_queue<Item, vector<Item>, greater<Item>> heap(greater<Item>(),
                                                             move(items));
      const size_t keep = max(budget, min(active, live / 2));
      while (live > keep) {
        auto [old, freq, i] = heap.top();
        heap.pop();
        if (old != loss[i] || freq != use[i]) {
          heap.emplace(loss[i], use[i], i);
          continue;
        }
        if (use[i]) {
          trie.encode(words[i], true, i);
          for (Id part : trie.ids)
            if (part >= 256) {
              use[part] += use[i];
              loss[part] += use[i];
            }
        }
        trie.live[i] = 0;
        --live;
      }
    }
    vector<string> compact;
    for (Id i = 0; i < words.size(); ++i)
      if (trie.live[i])
        compact.push_back(move(words[i]));
    words.swap(compact);
  }
};
