// bptool: between the binpack files of the trainer and whole games in Monty's value format, which
// "lc0 relabel" reads (43 bytes with the start position and the result, then a move of 16 bits and a
// score of 16 bits for every position, then four zero bytes).
//
// bptool games IN.binpack OUT.games [MAX]
//     The chains of a binpack file as games. With JOIN=1 in the environment the move that leads to
//     the next position replaces a move that was not played (raw Leela files), so that games stay
//     whole.
// bptool single IN.binpack OUT.games [MAX]
//     Every position as a game of its own, also the samples of search trees (ply 9999). With EVERY=N
//     one position of N, drawn by SEED.
// bptool pack IN.games VALUES TABLE OUT.binpack
//     Games and the values of the network as a binpack file. TABLE holds the score for
//     (Q + 1) * 32768, 65,537 numbers of 16 bits. Positions without a value get the score 32002,
//     with SPARSE=1 they are left out. With TREE=1 every position gets the ply 9999.
// bptool split IN.games PREFIX BYTES
//     Pieces of about so many bytes, whole games only.
// bptool scores IN.binpack OUT.i16
//     The score of every position in the order of the file.
// bptool stat IN.games [MAX]
//     Lengths, men, scores and results of the games.
//
// g++ -O2 -std=c++20 -I NNUE_PYTORCH/data_loader/cpp bptool.cpp -o bptool

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "lib/binpack.h"
using namespace binpack;
using u8 = uint8_t;
using u16 = uint16_t;
using u64 = uint64_t;
using u32 = uint32_t;
struct Label {
    u32 game;
    u16 ply, zero;
    float q, d;
};
static u64 U64(const u8* p) {
    u64 x;
    memcpy(&x, p, 8);
    return x;
}
static u16 U16(const u8* p) {
    u16 x;
    memcpy(&x, p, 2);
    return x;
}
static std::vector<u8> slurp(const std::string& f) {
    std::ifstream i(f, std::ios::binary | std::ios::ate);
    if (!i) {
        std::cerr << "cannot read " << f << "\n";
        exit(1);
    }
    std::vector<u8> d(i.tellg());
    i.seekg(0);
    i.read((char*)d.data(), d.size());
    return d;
}
static std::string fen(const u8* p) {
    const u64 blk = U64(p), rqk = U64(p + 8), nbk = U64(p + 16), pbq = U64(p + 24),
              occ = rqk | nbk | pbq, pnb = occ ^ rqk, prq = occ ^ nbk, nrk = occ ^ pbq;
    const u64 set[6] = {pnb & prq, pnb & nrk,       pnb & nbk & pbq,
                        prq & nrk, pbq & prq & rqk, nbk & rqk};
    std::string f;
    for (int r = 7; r >= 0; --r) {
        int e = 0;
        for (int c = 0; c < 8; ++c) {
            u64 b = 1ULL << (8 * r + c);
            if (!(occ & b)) {
                ++e;
                continue;
            }
            if (e) {
                f += char('0' + e);
                e = 0;
            }
            int k = 0;
            while (k < 5 && !(set[k] & b)) ++k;
            f += (blk & b) ? "pnbrqk"[k] : "PNBRQK"[k];
        }
        if (e) f += char('0' + e);
        if (r) f += '/';
    }
    f += p[32] ? " b " : " w ";
    std::string c;
    int g = p[34];
    if (g & 4) c += 'K';
    if (g & 8) c += 'Q';
    if (g & 1) c += 'k';
    if (g & 2) c += 'q';
    f += c.empty() ? "-" : c;
    f += ' ';
    if (p[33]) {
        f += char('a' + (p[33] & 7));
        f += char('1' + (p[33] >> 3));
    } else
        f += '-';
    return f + ' ' + std::to_string(p[35]) + ' ' + std::to_string(U16(p + 36));
}
static bool standard(const u8* p) {
    return (!(p[34] & 8) || p[38] == 0) && (!(p[34] & 4) || p[39] == 7) &&
           (!(p[34] & 2) || p[40] == 0) && (!(p[34] & 1) || p[41] == 7);
}
static chess::Move move_of(u16 m, chess::Color us) {
    using namespace chess;
    Square a = Square(m >> 10), b = Square((m >> 4) & 63);
    int f = m & 15;
    if (f == 2) return Move::castle(CastleType::Short, us);
    if (f == 3) return Move::castle(CastleType::Long, us);
    if (f == 5) return Move::enPassant(a, b);
    if (f & 8) {
        static const PieceType t[4] = {PieceType::Knight, PieceType::Bishop, PieceType::Rook,
                                       PieceType::Queen};
        return Move::promotion(a, b, Piece(t[f & 3], us));
    }
    return Move::normal(a, b);
}
template <class F>
static size_t each(const std::vector<u8>& d, size_t mx, F f) {
    size_t g = 0;
    for (size_t i = 0; i + 47 <= d.size();) {
        size_t e = i + 43;
        while (e + 4 <= d.size() && (d[e] | d[e + 1] | d[e + 2] | d[e + 3])) e += 4;
        if (e + 4 > d.size()) break;
        f(g, d.data() + i, (e - i - 43) / 4);
        i = e + 4;
        if (++g == mx) break;
    }
    return g;
}

static void header(const chess::Position& P, int result,
                   std::vector<u8>& o) {  // result of white, 0 1 2
    using namespace chess;
    u64 bb[6] = {}, blk = 0;
    for (int s = 0; s < 64; ++s) {
        Piece x = P.pieceAt(Square(s));
        if (x == Piece::none()) continue;
        bb[int(x.type())] |= 1ULL << s;
        if (x.color() == Color::Black) blk |= 1ULL << s;
    }
    const u64 pw = bb[0], n = bb[1], b = bb[2], r = bb[3], q = bb[4], k = bb[5];
    u64 w[4] = {blk, r | q | k, n | b | k, pw | b | q};
    u8 h[43] = {};
    memcpy(h, w, 32);
    h[32] = P.sideToMove() == Color::Black;
    h[33] = P.epSquare() == Square::none() ? 0 : u8(int(P.epSquare()));
    auto c = P.castlingRights();
    h[34] = (contains(c, CastlingRights::WhiteQueenSide) ? 8 : 0) |
            (contains(c, CastlingRights::WhiteKingSide) ? 4 : 0) |
            (contains(c, CastlingRights::BlackQueenSide) ? 2 : 0) |
            (contains(c, CastlingRights::BlackKingSide) ? 1 : 0);
    h[35] = P.rule50Counter();
    u16 fm = u16(P.ply() / 2 + 1);
    memcpy(h + 36, &fm, 2);
    h[38] = 0;
    h[39] = 7;
    h[40] = 0;
    h[41] = 7;
    h[42] = u8(result);
    o.insert(o.end(), h, h + 43);
}
static u16 code(const chess::Position& P, const chess::Move& m) {  // Monty's 16 bits of a move
    int f = 0, to = int(m.to);
    bool cap = P.pieceAt(m.to) != chess::Piece::none();
    if (m.type == chess::MoveType::Castle) {
        f = int(m.to) > int(m.from) ? 2 : 3;
        to = int(m.from) + (f == 2 ? 2 : -2);
    } else if (m.type == chess::MoveType::EnPassant)
        f = 5;
    else if (m.type == chess::MoveType::Promotion)
        f = 8 + (cap ? 4 : 0) + int(m.promotedPiece.type()) - 1;
    else
        f = cap ? 4 : 0;
    return u16(int(m.from) << 10 | to << 4 | f);
}
int main(int c, char** v) {
    std::string mode = c > 1 ? v[1] : "";
    if (mode == "games" || mode == "single") {
        const bool single = mode == "single", join = !single && getenv("JOIN");
        size_t linked = 0;
        CompressedTrainingDataEntryReader rd(v[2]);
        std::ofstream o(v[3], std::ios::binary);
        size_t mx = c > 4 ? atoll(v[4]) : ~0ULL, games = 0, n = 0;
        std::vector<u8> b;
        TrainingDataEntry last{};
        bool open = false;
        const u64 one_in = getenv("EVERY") ? atoll(getenv("EVERY")) : 1;
        u64 seen = getenv("SEED") ? atoll(getenv("SEED")) << 32 : 0;
        size_t head = 0;
        auto end = [&] {
            if (open) {
                if (join)
                    b[head + 42] =
                        u8((last.pos.sideToMove() == chess::Color::White ? last.result
                                                                         : -last.result) +
                           1); /* raw files have a result for every position: the last one counts */
                b.insert(b.end(), 4, 0);
                if (b.size() > (1 << 22)) {
                    o.write((char*)b.data(), b.size());
                    b.clear();
                }
            }
            open = false;
        };
        while (rd.hasNext()) {
            auto e = rd.next();
            if (single) {
                if (games == mx) break;
                if (one_in > 1 && (seen++ * 0x9E3779B97F4A7C15ULL >> 40) % one_in) continue;
                if (e.ply == 9999) e.ply = 40 + (e.pos.sideToMove() == chess::Color::Black);
            } else if (e.ply == 9999)
                continue;
            e.pos.setPly(e.ply);
            if (join && open && !isContinuation(last, e) &&
                e.ply ==
                    last.ply +
                        1) {  // raw Leela files give the best move, not the played one: the move that leads to the next position goes into the game
                bool found = false;
                chess::movegen::forEachLegalMove(last.pos, [&](chess::Move m) {
                    if (found) return;
                    auto Q = last.pos.afterMove(m);
                    if (Q.sideToMove() == e.pos.sideToMove() &&
                        static_cast<const chess::Board&>(Q) ==
                            static_cast<const chess::Board&>(e.pos)) {
                        found = true;
                        last.move = m;
                    }
                });
                if (found) {
                    const u16 w = code(last.pos, last.move);
                    memcpy(b.data() + b.size() - 4, &w, 2);
                    ++linked;
                } else {
                    end();
                }
            } else if (join && open && !isContinuation(last, e))
                end();
            if (single || !open || (!join && !isContinuation(last, e))) {
                end();
                if (games == mx) break;
                ++games;
                int r = e.pos.sideToMove() == chess::Color::White ? e.result : -e.result;
                head = b.size();
                header(e.pos, r + 1, b);
                open = true;
            }
            u16 w[2] = {code(e.pos, e.move), u16(e.score)};
            if (!w[0]) {
                std::cerr << "a zero move\n";
                return 1;
            }
            b.insert(b.end(), (u8*)w, (u8*)w + 4);
            ++n;
            last = e;
        }
        end();
        o.write((char*)b.data(), b.size());
        std::cout << games << " chains, " << n << " positions";
        if (join)
            std::cout << ", " << linked << " joined by the move that leads to the next position";
        std::cout << "\n";
        return 0;
    }
    if (mode ==
        "scores") {  // the score of every position in the order of the file, int16 (32002 = no label)
        CompressedTrainingDataEntryReader rd(v[2]);
        std::ofstream o(v[3], std::ios::binary);
        std::vector<int16_t> b;
        size_t n = 0;
        auto out = [&] {
            o.write((char*)b.data(), b.size() * 2);
            n += b.size();
            b.clear();
        };
        while (rd.hasNext()) {
            b.push_back(int16_t(rd.next().score));
            if (b.size() == 1 << 20) out();
        }
        out();
        std::cout << n << " positions\n";
        return 0;
    }
    if (mode == "pack") {
        auto d = slurp(v[2]), lb = slurp(v[3]), tb = slurp(v[4]);
        if (tb.size() != 2 * 65537) {
            std::cerr << "table\n";
            return 1;
        }
        const int16_t* T = (int16_t*)tb.data();
        size_t nl = lb.size() / sizeof(Label);
        std::vector<Label> L(nl);
        memcpy(L.data(), lb.data(), nl * sizeof(Label));
        std::sort(L.begin(), L.end(), [](const Label& a, const Label& b) {
            return a.game != b.game ? a.game < b.game : a.ply < b.ply;
        });
        std::remove(v[5]);
        size_t k = 0, used = 0, odd = 0, bad = 0, illegal = 0;
        {
            const bool sparse = getenv("SPARSE"), tree = getenv("TREE");
            CompressedTrainingDataEntryWriter w(v[5]);
            each(d, ~0ULL, [&](size_t g, const u8* p, size_t n) {
                while (k < nl && L[k].game < g) ++k;
                size_t a = k;
                while (k < nl && L[k].game == g) ++k;
                if (a == k) return;
                if (!standard(p)) {
                    ++odd;
                    return;
                }
                chess::Position P;
                if (!P.trySet(fen(p))) {
                    ++bad;
                    return;
                }
                int ply = 2 * (U16(p + 36) - 1) + (p[32] ? 1 : 0), res = int(p[42]) - 1;
                size_t lastl = L[k - 1].ply, first = L[a].ply;
                size_t j = a;
                for (size_t i = 0; i <= lastl && i < n;
                     ++i) {  // from the first to the last position with a value
                    TrainingDataEntry e;
                    e.pos = P;
                    e.pos.setPly(ply + i);
                    e.ply = ply + i;
                    e.move = move_of(U16(p + 43 + 4 * i), P.sideToMove());
                    e.result = P.sideToMove() == chess::Color::White ? res : -res;
                    e.score = 32002;
                    if (!P.isMoveLegal(e.move)) {
                        ++illegal;
                        return;
                    }
                    if (j < k && L[j].ply == i) {
                        float q = std::clamp(L[j].q, -1.f, 1.f);
                        e.score = T[int((q + 1) * 32768 + .5f)];
                        ++j;
                        ++used;
                    }
                    if (tree) e.ply = 9999, e.pos.setPly(9999);
                    if (i >= first && (!sparse || e.score != 32002)) w.addTrainingDataEntry(e);
                    P = P.afterMove(e.move);
                }
            });
        }
        std::cout << used << " of " << nl << " values packed; games left out: " << odd
                  << " with other castling files, " << bad << " bad, " << illegal
                  << " with an illegal move\n";
        return 0;
    }
    if (mode == "split") {
        auto d = slurp(v[2]);
        const size_t B = atoll(v[4]);
        size_t a = 0, e = 0, k = 0, g = 0;
        auto put = [&] {
            if (e == a) return;
            char b[32];
            snprintf(b, 32, ".%04zu.games", k++);
            std::ofstream o(v[3] + std::string(b) + ".tmp", std::ios::binary);
            o.write((char*)d.data() + a, e - a);
            o.close();
            std::rename((v[3] + std::string(b) + ".tmp").c_str(), (v[3] + std::string(b)).c_str());
            a = e;
        };
        each(d, ~0ULL, [&](size_t, const u8* p, size_t n) {
            e = p - d.data() + 47 + 4 * n;
            ++g;
            if (e - a >= B) put();
        });
        put();
        std::cout << g << " games, " << k << " pieces, " << d.size() - e
                  << " bytes of a cut game left out\n";
        return 0;
    }
    if (mode == "stat") {
        auto d = slurp(v[2]);
        size_t mx = c > 3 ? atoll(v[3]) : ~0ULL, n = 0, odd = 0, cap = 0;
        long men[33] = {}, res[3] = {}, sc[9] = {}, len[8] = {}, st[8] = {};
        static const int lim[8] = {30, 100, 200, 300, 450, 700, 1000, 2000};
        size_t g = each(d, mx, [&](size_t, const u8* p, size_t k) {
            n += k;
            odd += !standard(p);
            ++res[p[42] % 3];
            ++len[std::min<size_t>(k / 40, 7)];
            ++st[std::min(U16(p + 36) / 4, 7)];
            int m = __builtin_popcountll(U64(p + 8) | U64(p + 16) | U64(p + 24));
            for (size_t i = 0; i < k; ++i) {
                u16 w = U16(p + 43 + 4 * i);
                int s = std::abs(int(int16_t(U16(p + 45 + 4 * i))));
                int b = 0;
                while (b < 8 && s >= lim[b]) ++b;
                ++sc[b];
                ++men[m];
                if (w & 4) {
                    ++cap;
                    --m;
                }
            }
        });
        printf(
            "%zu games, %zu positions (%.1f a game), %zu games with other castling files, moves "
            "that capture %.1f %%\nresults for white 0 1/2 1: %.3f %.3f %.3f\nlength (steps of "
            "40): ",
            g, n, double(n) / g, odd, 100. * cap / n, double(res[0]) / g, double(res[1]) / g,
            double(res[2]) / g);
        for (long x : len) printf("%.3f ", double(x) / g);
        printf("\nfirst move number (steps of 4): ");
        for (long x : st) printf("%.3f ", double(x) / g);
        printf("\n|score| below 30 100 200 300 450 700 1000 2000 more: ");
        for (long x : sc) printf("%.3f ", double(x) / n);
        printf("\nmen 32..2: ");
        for (int i = 32; i > 1; --i) printf("%.1f ", 100. * men[i] / n);
        printf("\n");
        return 0;
    }
    std::cerr << "bptool games|single|pack|scores|split|stat\n";
    return 2;
}
