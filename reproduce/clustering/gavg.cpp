// Fold-gated average linkage (exact greedy, closest pair first).
// Clusters A, B may merge only if connected by a gate edge; they merge while the mean pairwise cosine distance over
// their member domains, 1 - S_A.S_B / (n_A n_B), is <= thr (S = sum of normalised member embeddings, n = members).
// Inputs (binary, little endian): edges.bin int32 pairs (a, b); S.bin float32 U x dim; n.bin float64 U.
// Output: labels int32 U (cluster root per unit), merges.tsv (a, b, distance, size).
// Usage: gavg U DIM THR edges.bin S.bin n.bin labels.bin merges.tsv
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <queue>
#include <algorithm>
#include <ctime>

struct Entry { float d; int32_t a, b; int32_t va, vb; };
struct Cmp { bool operator()(const Entry& x, const Entry& y) const { return x.d > y.d; } };

static std::vector<int32_t> parent;
static inline int32_t find(int32_t x) { while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; } return x; }

template <class T> std::vector<T> readall(const char* p, size_t n) {
  std::vector<T> v(n); FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
  if (fread(v.data(), sizeof(T), n, f) != n) { fprintf(stderr, "short read %s\n", p); exit(1); } fclose(f); return v;
}
static size_t fsize(const char* p) { FILE* f = fopen(p, "rb"); fseek(f, 0, SEEK_END); size_t s = ftell(f); fclose(f); return s; }

int main(int argc, char** argv) {
  if (argc != 9) { fprintf(stderr, "usage: gavg U DIM THR edges.bin S.bin n.bin labels.bin merges.tsv\n"); return 1; }
  const int32_t U = atoi(argv[1]); const int DIM = atoi(argv[2]); const double thr = atof(argv[3]);
  const size_t E = fsize(argv[4]) / 8;
  std::vector<int32_t> ed = readall<int32_t>(argv[4], 2 * E);
  std::vector<double> S(size_t(U) * DIM);
  { std::vector<float> Sf = readall<float>(argv[5], size_t(U) * DIM); for (size_t i = 0; i < Sf.size(); i++) S[i] = Sf[i]; }
  std::vector<double> n = readall<double>(argv[6], U);
  auto dist = [&](int32_t a, int32_t b) {
    const double* x = &S[size_t(a) * DIM]; const double* y = &S[size_t(b) * DIM]; double s = 0;
    for (int k = 0; k < DIM; k++) s += x[k] * y[k];
    return 1.0 - s / (n[a] * n[b]);
  };
  std::vector<std::vector<int32_t>> adj(U);
  { std::vector<uint32_t> deg(U, 0);
    for (size_t i = 0; i < E; i++) { deg[ed[2 * i]]++; deg[ed[2 * i + 1]]++; }
    for (int32_t u = 0; u < U; u++) adj[u].reserve(deg[u]); }
  parent.resize(U); for (int32_t u = 0; u < U; u++) parent[u] = u;
  std::vector<int32_t> ver(U, 0), stamp(U, -1);
  std::vector<char> alive(U); for (int32_t u = 0; u < U; u++) alive[u] = n[u] > 0;
  std::priority_queue<Entry, std::vector<Entry>, Cmp> heap;
  for (size_t i = 0; i < E; i++) {
    int32_t a = ed[2 * i], b = ed[2 * i + 1];
    if (a == b || !alive[a] || !alive[b]) continue;
    adj[a].push_back(b); adj[b].push_back(a);
    double d = dist(a, b); if (d <= thr) heap.push({float(d), a, b, 0, 0});
  }
  std::vector<int32_t>().swap(ed);
  fprintf(stderr, "[gavg] U=%d E=%zu thr=%.3f initial heap %zu\n", U, E, thr, heap.size());
  FILE* mf = fopen(argv[8], "w"); size_t merges = 0, evals = 0; int stampc = 0; time_t t0 = time(0);
  while (!heap.empty()) {
    Entry e = heap.top(); heap.pop();
    if (e.d > thr) break;
    if (!alive[e.a] || !alive[e.b] || ver[e.a] != e.va || ver[e.b] != e.vb) continue;
    int32_t a = e.a, b = e.b;
    if (adj[a].size() < adj[b].size()) std::swap(a, b);           // merge the smaller neighbour list into the larger
    for (int k = 0; k < DIM; k++) S[size_t(a) * DIM + k] += S[size_t(b) * DIM + k];
    n[a] += n[b]; alive[b] = 0; parent[b] = a; ver[a]++;
    adj[a].insert(adj[a].end(), adj[b].begin(), adj[b].end()); std::vector<int32_t>().swap(adj[b]);
    // map neighbours to current roots, drop self and duplicates, re-evaluate distances to the merged cluster
    ++stampc; stamp[a] = stampc; size_t w = 0;
    for (size_t i = 0; i < adj[a].size(); i++) {
      int32_t z = find(adj[a][i]);
      if (stamp[z] == stampc || !alive[z]) continue;
      stamp[z] = stampc; adj[a][w++] = z;
      double d = dist(a, z); evals++;
      if (d <= thr) heap.push({float(d), std::min(a, z), std::max(a, z), ver[std::min(a, z)], ver[std::max(a, z)]});
    }
    adj[a].resize(w);
    fprintf(mf, "%d\t%d\t%.5f\t%.0f\n", a, b, e.d, n[a]); merges++;
    if (merges % 1000000 == 0) fprintf(stderr, "[gavg] %zu merges, %zu evals, heap %zu, %lds\n", merges, evals, heap.size(), long(time(0) - t0));
  }
  fclose(mf);
  std::vector<int32_t> lab(U); for (int32_t u = 0; u < U; u++) lab[u] = find(u);
  FILE* lf = fopen(argv[7], "wb"); fwrite(lab.data(), sizeof(int32_t), U, lf); fclose(lf);
  fprintf(stderr, "[gavg] done: %zu merges, %zu distance evaluations, %lds\n", merges, evals, long(time(0) - t0));
  return 0;
}
