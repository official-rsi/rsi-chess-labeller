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

#include "tools/relabel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "chess/pgn.h"
#include "chess/position.h"
#include "neural/register.h"
#include "neural/shared_params.h"
#include "utils/exception.h"
#include "utils/optionsparser.h"

namespace lczero {
namespace {

const OptionId kGamesId{
    "games", "", "PGN file with the games, plain or compressed by gzip."};
const OptionId kLabelsId{
    "labels", "",
    "File for the values: two 32-bit floats for every position, Q and D from "
    "the side to move. The positions before each move of a game, game after "
    "game, in the order of the PGN file."};
const OptionId kThreadsId{"threads", "Threads",
                          "Number of (CPU) worker threads to use.", 't'};
const OptionId kBatchSizeId{
    "batch", "",
    "Number of positions in a batch. 0 takes what the backend recommends."};

struct Label {
  float q;
  float d;
};

}  // namespace

void Relabel() {
  OptionsParser options;
  SharedBackendParams::Populate(&options);
  options.Add<StringOption>(kGamesId);
  options.Add<StringOption>(kLabelsId);
  options.Add<IntOption>(kThreadsId, 1, 256) = 2;
  options.Add<IntOption>(kBatchSizeId, 0, 65536) = 0;
  if (!options.ProcessAllFlags()) return;
  const OptionsDict dict = options.GetOptionsDict();

  PgnReader reader;
  reader.AddPgnFile(dict.Get<std::string>(kGamesId));
  const std::vector<Opening> games = reader.ReleaseGames();

  // The labels of game i begin at first[i].
  std::vector<size_t> first(games.size() + 1);
  for (size_t i = 0; i < games.size(); ++i) {
    first[i + 1] = first[i] + games[i].moves.size();
  }
  std::vector<Label> labels(first.back());

  const auto backend = BackendManager::Get()->CreateFromParams(dict);
  const BackendAttributes attributes = backend->GetAttributes();
  size_t batch_size = dict.Get<int>(kBatchSizeId);
  if (batch_size == 0) batch_size = attributes.recommended_batch_size;
  if (batch_size > static_cast<size_t>(attributes.maximum_batch_size)) {
    throw Exception("The backend does not allow such a large batch.");
  }

  const auto start = std::chrono::steady_clock::now();
  std::atomic<size_t> next_game = 0;
  std::atomic<size_t> bad_game = games.size();
  auto worker = [&]() {
    auto computation = backend->CreateComputation();
    size_t i;
    while ((i = next_game++) < games.size()) {
      const MoveList& moves = games[i].moves;
      PositionHistory history;
      history.Reset(Position::FromFen(games[i].start_fen));
      for (size_t ply = 0; ply < moves.size(); ++ply) {
        Label& label = labels[first[i] + ply];
        computation->AddInput(EvalPosition{history.GetPositions(), {}},
                              EvalResultPtr{.q = &label.q, .d = &label.d});
        if (computation->UsedBatchSize() == batch_size) {
          computation->ComputeBlocking();
          computation = backend->CreateComputation();
        }
        // The history wants every move from the view of the side that makes it.
        Move move = moves[ply];
        if (history.IsBlackToMove()) move.Flip();
        const MoveList legal = history.Last().GetBoard().GenerateLegalMoves();
        if (std::find(legal.begin(), legal.end(), move) == legal.end()) {
          bad_game = i;
          return;
        }
        history.Append(move);
      }
    }
    if (computation->UsedBatchSize() > 0) computation->ComputeBlocking();
  };
  std::vector<std::thread> threads;
  for (int i = 0; i < dict.Get<int>(kThreadsId); ++i) {
    threads.emplace_back(worker);
  }
  for (auto& thread : threads) thread.join();
  if (bad_game < games.size()) {
    throw Exception("Illegal move in game " + std::to_string(bad_game + 1) +
                    ".");
  }

  std::ofstream file(dict.Get<std::string>(kLabelsId), std::ios::binary);
  file.write(reinterpret_cast<const char*>(labels.data()),
             labels.size() * sizeof(Label));
  if (!file.flush()) throw Exception("Cannot write the labels.");

  const std::chrono::duration<double> time =
      std::chrono::steady_clock::now() - start;
  std::cout << labels.size() << " positions of " << games.size() << " games, "
            << static_cast<size_t>(labels.size() / time.count())
            << " positions per second" << std::endl;
}

}  // namespace lczero
