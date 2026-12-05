// Previous research trainer, retained for reproducing its end-to-end benchmark.
template <class W> struct Graph {
  vector<W> endpoint, shorter;
  vector<Id> length;
  Encoder trie;
  Graph(const vector<string> &words)
      : endpoint(dataBytes.size()), shorter(words.size()), trie(words) {
    length = trie.length;
    for (auto &node : trie.states)
      if (node.token)
        shorter[node.token] = trie.states[node.output].token;
#pragma omp parallel for schedule(dynamic, 128)
    for (size_t d = 1; d < recordEnds.size(); ++d) {
      Id state = 0;
      for (Id i = recordEnds[d - 1]; i < recordEnds[d]; ++i) {
        uint8_t c = dataBytes[i];
        Id t;
        while (!(t = trie.step(state, c)) && state)
          state = trie.states[state].fail;
        state = t;
        endpoint[i] = trie.states[t].token
                          ? trie.states[t].token
                          : trie.states[trie.states[t].output].token;
      }
    }
  }
  void prune(vector<string> &words, size_t budget) {
    size_t live = words.size() - 256;
    vector<W> first(words.size()), next(words.size());
    vector<char> accepted;
    Wide acceptedCost = UINT64_MAX;
    size_t swapLimit = budget;
    while (live > budget || prepareRefit) {
      bool exchange = prepareRefit && live == budget;
      Wide total = 0;
      for (Id i = 256; i < words.size(); ++i) {
        W w = i;
        while (w && !trie.live[w])
          w = shorter[w];
        first[i] = w;
      }
      for (Id i = 256; i < words.size(); ++i)
        next[i] = first[shorter[i]];
      vector<Wide> use(words.size()), loss(words.size()),
          gain(exchange ? words.size() : 0);
#pragma omp parallel reduction(+ : total)
      {
        vector<Wide> uses(words.size()), credit(words.size()),
            gains(gain.size());
        vector<Id> front, back, chosen, cutIndex, owners, cuts, penalty;
#pragma omp for schedule(dynamic, 128)
        for (size_t d = 1; d < recordEnds.size(); ++d) {
          Id base = recordEnds[d - 1], n = recordEnds[d] - base;
          // Prefix shortest paths and one optimal predecessor per byte
          // boundary.
          front.resize(n + 1);
          chosen.resize(n + 1);
          front[0] = 0;
          for (Id j = 1; j <= n; ++j) {
            Id best = UINT32_MAX, id = 0;
            for (W w = first[endpoint[base + j - 1]]; w; w = next[w]) {
              Id v = front[j - length[w]] + 1;
              if (v < best || (v == best && w < id)) {
                best = v;
                id = w;
              }
            }
            // All single-byte IDs precede learned IDs.
            if (front[j - 1] + 1 <= best) {
              id = 0;
              best = front[j - 1] + 1;
            }
            front[j] = best;
            chosen[j] = id;
          }
          total += front[n];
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
            penalty.push_back(length[w] - 1);
            ++uses[w];
            j -= length[w];
          }
          if (cuts.empty() && !exchange)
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
          back.assign(n + 1, n + 1);
          back[n] = 0;
          for (Id j = n; j; --j) {
            Id step = back[j] + 1;
            back[j - 1] = min(back[j - 1], step);
            if (exchange) {
              for (W w = endpoint[base + j - 1]; w; w = shorter[w]) {
                if (trie.live[w])
                  continue;
                Id alternate = front[j - length[w]] + step;
                if (alternate < front[n])
                  gains[w] += front[n] - alternate;
              }
            }
            Id hi = cutIndex[j];
            if (cutIndex[j - 1] != hi)
              penalty[hi - 1] =
                  min(penalty[hi - 1], front[j - 1] + step - front[n]);
            for (W w = first[endpoint[base + j - 1]]; w; w = next[w]) {
              Id i = j - length[w];
              back[i] = min(back[i], step);
              Id delta = front[i] + step - front[n];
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
        if (total >= acceptedCost) {
          trie.live = accepted;
          break;
        }
        acceptedCost = total;
        accepted = trie.live;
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
        size_t changed = 0;
        while (changed < min({swapLimit, add.size(), drop.size()}) &&
               gain[add[changed]] > loss[drop[changed]]) {
          trie.live[add[changed]] = 1;
          ++live;
          ++changed;
        }
        if (!changed)
          break;
        swapLimit = changed / 2;
        continue;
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
      const size_t budgetBits = 32 - __builtin_clz(unsigned(budget));
      const size_t batch =
          max<size_t>(1, live / (prepareRefit ? 2 : budgetBits));
      const size_t keep = max(budget, min(active, live - batch));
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
