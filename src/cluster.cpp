#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
using namespace std;
constexpr int F = 20, H = 16, A = 20;
struct Node {
  int c = 40, m = 90;
};
struct Event {
  int vm, c, m, del;
};
struct Result {
  int count, end, used_cpu, used_mem, fail_cpu, fail_mem;
};
inline void encode(float *x, Node l, Node r, int c, int m, bool dual,
                   int server, int n) {
  int u = l.c - c, v = l.m - m, p = r.c - (dual ? c : 0),
      q = r.m - (dual ? m : 0);
  int b = min(2 * l.c, l.m), d = min(2 * r.c, r.m), i = min(2 * u, v),
      j = min(2 * p, q);
  int s = min(b, d), t = min(i, j);
  x[0] = l.c / 40.;
  x[1] = l.m / 90.;
  x[2] = r.c / 40.;
  x[3] = r.m / 90.;
  x[4] = c / 40.;
  x[5] = m / 90.;
  x[6] = dual;
  x[7] = server / double(n);
  x[8] = (b + d) / 160.;
  x[9] = (b - d) / 80.;
  x[10] = (s - t) / double(2 * c);
  x[11] = (abs(2 * u - v) + abs(2 * p - q) - abs(2 * l.c - l.m) -
           abs(2 * r.c - r.m)) /
          double(2 * c);
  x[12] = s / 8 - t / 8;
  x[13] = s / 64 - t / 64;
  x[14] = (i % 4 + j % 4 - b % 4 - d % 4) / 4.;
  x[15] = int(u == 0 || v == 0) + (dual && (p == 0 || q == 0));
  x[16] =
      (min(u, v / 4) + min(p, q / 4) - min(l.c, l.m / 4) - min(r.c, r.m / 4)) /
      double(c);
  x[17] = (abs(9 * (l.c - r.c) + 4 * (l.m - r.m)) -
           abs(9 * (u - p) + 4 * (v - q))) /
          double(9 * c + 4 * m);
  x[18] = min(u, p) / 40.;
  x[19] = min(v, q) / 90.;
}
// Dueling DQN: V and mean A cancel in action comparison. There is no fallback
// rule.
inline double advantage(const float *x, const double *w) {
  double y[H];
  for (int h = 0; h < H; h++)
    y[h] = w[F * H + h];
  for (int f = 0; f < F; f++)
    for (int h = 0; h < H; h++)
      y[h] += w[f * H + h] * x[f];
  const double *head = w + F * H + H;
  double a = 0;
  for (int h = 0; h < H; h++)
    a += head[h] * max(y[h], 0.);
  for (int f = 0; f < F; f++)
    a += head[H + f] * x[f];
  return a;
}
extern "C" void roll(const Event *events, int rows, const int *idx, int ns,
                     int n, int horizon, int mode, unsigned seed,
                     const double *weights, Result *out, int *acts,
                     float *features, float *global) {
  // 0 BalanceFit; 1 Q-network; 2 pooled upper bound; 3 FirstFit.
  // 4 BestFit; 5 uniform RandomFit; 6 unmasked Q ranking with physical retries.
  vector<int> owner(241744, -1), pos(241744, -1);
  assert(n <= 10 && n > 0);
  for (int j = 0; j < ns; j++) {
    int start = idx[j], last = min(rows, start + horizon), i = start, cnt = 0,
        cpu = 0, mem = 0;
    minstd_rand rng(1u + seed * 241744u + start);
    array<Node, A> free{};
    for (; i < last; i++) {
      auto [vm, rc, rm, del] = events[i];
      bool dual = rm >= 16;
      int c = dual ? rc / 2 : rc, m = dual ? rm / 2 : rm, k = -1;
      assert(vm >= 0 && vm < 241744 && (!dual || (rc % 2 == 0 && rm % 2 == 0)));
      if (del) {
        if (owner[vm] != j)
          continue;
        k = pos[vm];
        owner[vm] = -1;
      } else {
        if (mode == 2) {
          if (cpu + rc > 80 * n || mem + rm > 180 * n)
            break;
          k = 0;
        } else {
          double best = -1.e100;
          int candidates[A], count = 0;
          double scores[A]{};
          for (int a = 0; a < 2 * n; a++) {
            Node l = free[a], r = free[a ^ 1];
            // Illegal candidates have the same zero vector as in the replay
            // buffer.
            if ((dual && (a & 1)) || l.c < c || l.m < m ||
                (dual && (r.c < c || r.m < m))) {
              if (mode == 6) {
                float zeros[F]{};
                scores[a] = advantage(zeros, weights);
              }
              continue;
            }
            candidates[count++] = a;
            double z = 0;
            if (mode == 0)
              z = dual ? -((l.c + r.c) / 40. + (l.m + r.m) / 90.)
                       : (l.c - r.c) / 40. + (l.m - r.m) / 90.;
            if (mode == 4)
              z = dual ? -((l.c + r.c) / 40. + (l.m + r.m) / 90.)
                       : -(l.c / 40. + l.m / 90.);
            if (mode == 1 || mode == 6 || features) {
              float x[F];
              encode(x, l, r, c, m, dual, a / 2, n);
              if (features)
                copy(x, x + F, features + (cnt * A + a) * F);
              if (mode == 1 || mode == 6)
                z = advantage(x, weights);
            }
            scores[a] = z;
            if (z > best) {
              best = z;
              k = a;
            }
          }
          if (mode == 5 && count) {
            // Rejection sampling avoids modulo bias. minstd_rand returns
            // [1,2147483646].
            unsigned v, limit = 2147483646u / count * count;
            do {
              v = rng() - 1;
            } while (v >= limit);
            k = candidates[v % count];
          }
          if (mode == 6) {
            int order[A];
            iota(order, order + 2 * n, 0);
            sort(order, order + 2 * n, [&](int a, int b) {
              return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
            });
            k = -1;
            for (int j2 = 0; j2 < 2 * n; j2++) {
              int a = order[j2];
              if (find(candidates, candidates + count, a) !=
                  candidates + count) {
                k = a;
                break;
              }
            }
          }
          if (k < 0)
            break;
        }
        if (global) {
          for (int a = 0; a < 2 * n; a++) {
            global[cnt * 43 + a * 2] = free[a].c / 40.;
            global[cnt * 43 + a * 2 + 1] = free[a].m / 90.;
          }
          global[cnt * 43 + 40] = rc / 80.;
          global[cnt * 43 + 41] = rm / 180.;
          global[cnt * 43 + 42] = n / 10.;
        }
        if (acts)
          acts[cnt] = k;
        cnt++;
        owner[vm] = j;
        pos[vm] = k;
      }
      int sign = del ? -1 : 1;
      cpu += sign * rc;
      mem += sign * rm;
      if (mode != 2)
        for (int a = k; a <= k + dual; a++) {
          free[a].c -= sign * c;
          free[a].m -= sign * m;
          assert(free[a].c >= 0 && free[a].c <= 40 && free[a].m >= 0 &&
                 free[a].m <= 90);
        }
    }
    out[j] = {cnt,
              i,
              cpu,
              mem,
              i < last ? events[i].c : 0,
              i < last ? events[i].m : 0};
  }
}
