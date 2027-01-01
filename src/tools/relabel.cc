/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2027 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "chess/board.h"
#include "chess/position.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "tools/relabel.h"
#include "utils/exception.h"
#include "utils/numa.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace {

const OptionId kGamesId{"games", "",
                        "File with games in Monty's value format."};
const OptionId kLabelsId{"labels", "", "File for the values."};
const OptionId kEveryId{
    "every", "",
    "Evaluate one of so many positions, drawn by a hash of game and ply."};
const OptionId kSeedId{"seed", "", "Seed of that hash."};
const OptionId kQuietId{"quiet-only", "",
                        "Leave out positions in check and positions whose move "
                        "captures or promotes (the trainer never reads them)."};
const OptionId kThreadsId{"threads", "Threads", "Worker threads.", 't'};
const OptionId kBatchId{"batch", "", "Positions in a batch."};
const OptionId kJobsId{
    "jobs", "",
    "Folder with *.games files: takes one after the other (several programs "
    "can share the folder) and writes *.lab beside it, until there is a file "
    "'stop', or a file 'end' and no work left."};
const OptionId kFarId{"far", "",
                      "Positions whose own score in the file is at least so "
                      "far from 0 are taken less often."};
const OptionId kFarEveryId{"far-every", "",
                           "Of those take only one of so many more."};
const OptionId kMarkedId{
    "marked", "",
    "Evaluate only positions with the mark 32001 in the score field (small "
    "games written by an engine: the moves before them are their history)."};

// Bytes in front of the moves of a game.
constexpr size_t kHeader = 43;

struct Game {
  const uint8_t* p;
  uint32_t moves;
};

// One record for every evaluated position.
struct Label {
  uint32_t game;  // number of the game in the file
  uint16_t ply;   // 0 = start position of the game
  uint16_t zero;
  float q;  // win minus loss, side to move
  float d;  // share of draws
};
static_assert(sizeof(Label) == 16);

uint64_t U64(const uint8_t* p) {
  uint64_t x;
  std::memcpy(&x, p, 8);
  return x;
}
uint16_t U16(const uint8_t* p) {
  uint16_t x;
  std::memcpy(&x, p, 2);
  return x;
}

// Start position as a FEN with the files of the castling rooks as letters.
std::string Fen(const uint8_t* p, int rook[2][2]) {
  const uint64_t black = U64(p), rqk = U64(p + 8), nbk = U64(p + 16),
                 pbq = U64(p + 24);
  const uint64_t occ = rqk | nbk | pbq;
  const uint64_t pnb = occ ^ rqk, prq = occ ^ nbk, nrk = occ ^ pbq;
  const uint64_t set[6] = {pnb & prq, pnb & nrk,       pnb & nbk & pbq,
                           prq & nrk, pbq & prq & rqk, nbk & rqk};
  const bool stm_black = p[32] > 0;
  const int ep = p[33], rights = p[34], halfmoves = p[35],
            fullmoves = U16(p + 36);
  for (int s = 0; s < 2; ++s)
    for (int k = 0; k < 2; ++k) rook[s][k] = p[38 + 2 * s + k];
  std::string f;
  for (int r = 7; r >= 0; --r) {
    int empty = 0;
    for (int c = 0; c < 8; ++c) {
      const uint64_t b = 1ULL << (8 * r + c);
      if (!(occ & b)) {
        ++empty;
        continue;
      }
      if (empty) {
        f += char('0' + empty);
        empty = 0;
      }
      int k = 0;
      while (k < 6 && !(set[k] & b)) ++k;
      if (k == 6) throw Exception("piece without a type");
      const char ch = "PNBRQK"[k];
      f += (black & b) ? char(ch + 32) : ch;
    }
    if (empty) f += char('0' + empty);
    if (r) f += '/';
  }
  f += stm_black ? " b " : " w ";
  std::string c;
  if (rights & 4) c += char('A' + rook[0][1]);
  if (rights & 8) c += char('A' + rook[0][0]);
  if (rights & 1) c += char('a' + rook[1][1]);
  if (rights & 2) c += char('a' + rook[1][0]);
  f += c.empty() ? "-" : c;
  f += ' ';
  if (ep) {
    f += char('a' + (ep & 7));
    f += char('1' + (ep >> 3));
  } else
    f += '-';
  return f + ' ' + std::to_string(halfmoves) + ' ' + std::to_string(fullmoves);
}

// Move in normal notation; castling as king takes rook.
std::string Uci(uint16_t m, const int rook[2][2]) {
  const int from = m >> 10, flag = m & 15;
  int to = (m >> 4) & 63;
  if (flag == 2 || flag == 3) {
    const int s = from >= 56;
    to = 56 * s + rook[s][flag == 2];
  }
  std::string u{char('a' + (from & 7)), char('1' + (from >> 3)),
                char('a' + (to & 7)), char('1' + (to >> 3))};
  if (flag & 8) u += "nbrq"[flag & 3];
  return u;
}

uint64_t Mix(uint64_t x) {
  x ^= x >> 31;
  x *= 0x7fb5d329728ea185ULL;
  x ^= x >> 27;
  x *= 0x81dadef4bc2dd44dULL;
  return x ^ (x >> 33);
}

}  // namespace

void Relabel() {
  OptionsParser options;
  SharedBackendParams::Populate(&options);
  Numa::Init(&options);
  options.Add<StringOption>(kGamesId) = "";
  options.Add<StringOption>(kLabelsId) = "";
  options.Add<IntOption>(kEveryId, 1, 1000000) = 1;
  options.Add<IntOption>(kSeedId, 0, 1000000000) = 1;
  options.Add<BoolOption>(kQuietId) = false;
  options.Add<IntOption>(kThreadsId, 1, 256) = 4;
  options.Add<IntOption>(kBatchId, 1, 4096) = 128;
  options.Add<StringOption>(kJobsId) = "";
  options.Add<BoolOption>(kMarkedId) = false;
  options.Add<IntOption>(kFarId, 0, 32767) = 1000;
  options.Add<IntOption>(kFarEveryId, 1, 1000) = 1;
  if (!options.ProcessAllFlags()) return;
  const auto dict = options.GetOptionsDict();
  const std::string jobs = dict.Get<std::string>(kJobsId);
  const int far = dict.Get<int>(kFarId), far_every = dict.Get<int>(kFarEveryId);
  const int every = dict.Get<int>(kEveryId),
            threads = dict.Get<int>(kThreadsId),
            batch = dict.Get<int>(kBatchId);
  const uint64_t seed = dict.Get<int>(kSeedId);
  const bool quiet = dict.Get<bool>(kQuietId);
  const bool marked = dict.Get<bool>(kMarkedId);

  auto backend = BackendManager::Get()->CreateFromParams(dict);
  const auto at = backend->GetAttributes();
  std::cerr << "relabel: batch " << batch << "; the backend recommends "
            << at.recommended_batch_size << ", allows " << at.maximum_batch_size
            << ", threads " << at.suggested_num_search_threads << std::endl;
  if (batch > at.maximum_batch_size)
    throw Exception("this batch is larger than the network program allows");

  auto file = [&](const std::string& in, const std::string& out) {
    std::ifstream f(in, std::ios::binary | std::ios::ate);
    if (!f) throw Exception("cannot read " + in);
    std::vector<uint8_t> data(f.tellg());
    f.seekg(0);
    f.read(reinterpret_cast<char*>(data.data()), data.size());
    std::vector<Game> games;
    for (size_t i = 0; i + kHeader + 4 <= data.size();) {
      size_t e = i + kHeader;
      while (e + 4 <= data.size() &&
             (data[e] | data[e + 1] | data[e + 2] | data[e + 3]))
        e += 4;
      if (e + 4 > data.size()) break;  // a game cut off at the end of the file
      games.push_back({data.data() + i, uint32_t((e - i - kHeader) / 4)});
      i = e + 4;
    }

    std::atomic<size_t> next{0}, done{0}, bad{0};
    std::mutex mutex;
    std::ofstream o(out, std::ios::binary);
    if (!o) throw Exception("cannot write " + out);
    const auto t0 = std::chrono::steady_clock::now();
    auto seconds = [&] {
      return std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                           t0)
          .count();
    };
    std::atomic<int> last{0};

    auto work = [&] {
      std::vector<Label> pend(batch), mine;
      size_t used = 0;
      auto comp = backend->CreateComputation();
      auto flush = [&] {
        if (!used) return;
        comp->ComputeBlocking();
        mine.insert(mine.end(), pend.begin(), pend.begin() + used);
        done += used;
        used = 0;
        comp = backend->CreateComputation();
        if (mine.size() > (1 << 18)) {
          std::lock_guard<std::mutex> l(mutex);
          o.write(reinterpret_cast<const char*>(mine.data()),
                  mine.size() * sizeof(Label));
          mine.clear();
        }
        const int s = int(seconds()) / 10;
        if (int x = last.load(); s > x && last.compare_exchange_strong(x, s))
          std::cerr << "relabel: " << done << " positions, "
                    << size_t(done / seconds()) << " a second, game " << next
                    << " of " << games.size() << std::endl;
      };
      for (size_t a; (a = next.fetch_add(16)) < games.size();)
        for (size_t g = a; g < std::min(a + 16, games.size()); ++g) {
          const uint8_t* m = games[g].p + kHeader;
          int rook[2][2];
          try {
            PositionHistory h;
            h.Reset(Position::FromFen(Fen(games[g].p, rook)));
            for (uint32_t ply = 0; ply < games[g].moves; ++ply) {
              const uint16_t mv = U16(m + 4 * ply);
              const bool noisy = (mv & 4) || (mv & 8);  // capture or promotion
              const int own = std::abs(int(int16_t(U16(m + 4 * ply + 2))));
              const int one_in = every * (own >= far ? far_every : 1);
              if (marked
                      ? own == 32001
                      : (one_in == 1 || Mix(seed * 0x9E3779B97F4A7C15ULL +
                                            (uint64_t(g) << 16) + ply) %
                                                one_in ==
                                            0) &&
                            !(quiet &&
                              (noisy || h.Last().GetBoard().IsUnderCheck()))) {
                pend[used] = {uint32_t(g), uint16_t(ply), 0, NAN, NAN};
                comp->AddInput(
                    EvalPosition{h.GetPositions(), {}},
                    EvalResultPtr{.q = &pend[used].q, .d = &pend[used].d});
                if (++used == size_t(batch)) flush();
              }
              h.Append(h.Last().GetBoard().ParseMove(Uci(mv, rook)));
            }
          } catch (const Exception& e) {
            if (bad++ < 5)
              std::cerr << "game " << g << ": " << e.what() << std::endl;
          }
        }
      flush();
      std::lock_guard<std::mutex> l(mutex);
      o.write(reinterpret_cast<const char*>(mine.data()),
              mine.size() * sizeof(Label));
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) pool.emplace_back(work);
    for (auto& t : pool) t.join();
    if (!o.flush()) throw Exception("cannot write " + out);
    std::cerr << "relabel: END " << games.size() << " games, " << done
              << " positions, " << bad << " games with errors, "
              << size_t(done / seconds()) << " a second, " << seconds() << " s"
              << std::endl;
  };

  if (jobs.empty())
    return file(dict.Get<std::string>(kGamesId),
                dict.Get<std::string>(kLabelsId));
  namespace fs = std::filesystem;
  for (int idle = 0;;) {
    if (fs::exists(jobs + "/stop")) break;
    const bool end = fs::exists(jobs + "/end");
    std::vector<std::string> todo;
    for (const auto& e : fs::directory_iterator(jobs))
      if (e.path().extension() == ".games") todo.push_back(e.path().string());
    std::sort(todo.begin(), todo.end());
    bool took = false;
    for (const auto& x : todo) {
      const std::string base = x.substr(0, x.size() - 6), mine = base + ".busy";
      if (std::rename(x.c_str(), mine.c_str()))
        continue;  // another program was quicker
      std::cerr << "relabel: job " << base << std::endl;
      file(mine, base + ".part");
      std::rename((base + ".part").c_str(), (base + ".lab").c_str());
      std::rename(mine.c_str(), (base + ".done").c_str());
      took = true;
      break;
    }
    if (took) {
      idle = 0;
      continue;
    }
    if (end) break;
    if (++idle % 60 == 1) std::cerr << "relabel: waiting for work" << std::endl;
    std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  std::cerr << "relabel: ENDED" << std::endl;
}

}  // namespace lczero
