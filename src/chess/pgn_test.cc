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

#include "chess/pgn.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>

namespace lczero {
namespace {

// The moves of all games in the notation of UCI, each game ends with a "|".
std::string ReadMoves(const std::string& pgn) {
  const auto path = std::filesystem::temp_directory_path() / "pgn_test.pgn";
  std::ofstream(path) << pgn;
  PgnReader reader;
  reader.AddPgnFile(path.string());
  std::filesystem::remove(path);
  std::string result;
  for (const Opening& game : reader.GetGames()) {
    for (const Move move : game.moves) result += move.ToString(false) + " ";
    result += "|";
  }
  return result;
}

const std::string kBlackBegins =
    "[FEN \"rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1\"]\n\n";

}  // namespace

TEST(PgnReader, WhiteBegins) {
  EXPECT_EQ(ReadMoves("[Event \"a\"]\n\n1. e4 e5 2. Nf3 Nc6 *\n"),
            "e2e4 e7e5 g1f3 b8c6 |");
}

TEST(PgnReader, MoveNumberBehindComment) {
  EXPECT_EQ(
      ReadMoves("[Event \"a\"]\n\n1. e4 {best} 1... e5 2.Nf3 2...Nc6 *\n"),
      "e2e4 e7e5 g1f3 b8c6 |");
}

TEST(PgnReader, BlackBegins) {
  EXPECT_EQ(ReadMoves(kBlackBegins + "1... e5 2. Nf3 Nc6 *\n\n" +
                      "[Event \"b\"]\n\n1. d4 d5 *\n"),
            "e7e5 g1f3 b8c6 |d2d4 d7d5 |");
}

// Re1 and Re8 are possible only when the rook has moved in the castling.
TEST(PgnReader, CastlingAsInUci) {
  EXPECT_EQ(ReadMoves("[Event \"a\"]\n\n1. e2e4 e7e5 2. g1f3 b8c6 3. f1c4 f8c5 "
                      "4. e1g1 g8f6 5. Re1 e8g8 6. a2a3 Re8 *\n"),
            "e2e4 e7e5 g1f3 b8c6 f1c4 f8c5 e1g1 g8f6 f1e1 e8g8 a2a3 f8e8 |");
}

TEST(PgnReader, PromotionAsInUci) {
  EXPECT_EQ(ReadMoves("[FEN \"8/P6k/8/8/8/8/8/K7 w - - 0 1\"]\n\n"
                      "1. a7a8q Kg7 2. Qb7+ *\n"),
            "a7a8q h7g7 a8b7 |");
}

}  // namespace lczero

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}
