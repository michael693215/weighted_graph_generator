// Headless flood-field sweep: times each solver at each grid size, reporting
// statistics PER SIZE (nothing is pooled across sizes). No window, no game code.
//
// Depends only on: graph.hpp, metrics.hpp, serial_dijkstra.hpp, parallel_dijkstra.hpp
//
// Example:
//   ./sweep --sizes=128,256,512,1024,2048 --threads=1,2,4,8 --deltas=0,50,150 --reps=30
#include "graph.hpp"
#include "metrics.hpp"
#include "parallel_dijkstra.hpp"
#include "serial_dijkstra.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

using clk = std::chrono::steady_clock;

double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// ---------------------------------------------------------------- options

struct Options {
    std::vector<std::int64_t> sizes{128, 256, 512, 1024, 2048}; // grid side n
    std::vector<int> threads{0};                                // 0 = OpenMP default
    std::vector<std::uint64_t> deltas{0};                       // 0 = auto
    std::vector<std::string> algos{"dijkstra", "dial", "omp"};

    // Graph parameters, same meaning as the driver's positional args.
    std::int64_t w_max = 100;
    int k = 0;
    float obstacle_d = 0.20f;
    std::uint64_t seed = 42;

    int warmup = 3;           // untimed runs per algorithm per size
    int reps = 30;            // timed runs per algorithm per size
    int min_reps = 5;         // never cut below this when the time budget is hit
    int targets = 8;          // distinct targets cycled through, identical for every algorithm
    double budget_s = 60.0;   // stop timing a size after this long (>= min_reps)
    double stop_ms = 5000.0;  // stop the sweep after a size where any median exceeds this
    bool verify = true;

    fs::path csv = "output/sweep.csv";
    fs::path raw = "output/sweep_raw.csv";
};

std::vector<std::string> split(const std::string& s, char sep = ',') {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, sep))
        if (!tok.empty()) out.push_back(tok);
    return out;
}

void usage() {
    std::cout <<
        "sweep [options]\n"
        "  --sizes=64,128,...     grid side lengths n (n x n cells)\n"
        "  --algos=dijkstra,dial,omp\n"
        "  --threads=0,2,4,8      OpenMP thread counts (0 = default); one config per value\n"
        "  --deltas=0,50,150      OpenMP delta values (0 = auto); crossed with --threads\n"
        "  --wmax=100 --k=0 --obstacle=0.2 --seed=42     graph parameters\n"
        "  --reps=30 --warmup=3 --min-reps=5 --targets=8\n"
        "  --budget=60            max seconds of timing per size\n"
        "  --stop-ms=5000         stop after a size where any median exceeds this\n"
        "  --no-verify            skip correctness checks\n"
        "  --csv=PATH --raw=PATH  summary CSV and per-run CSV\n";
}

bool parse(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&](const char* key) -> const char* {
            const std::size_t n = std::string(key).size();
            return a.compare(0, n, key) == 0 ? a.c_str() + n : nullptr;
        };
        if (a == "--help" || a == "-h") { usage(); return false; }
        else if (a == "--no-verify") o.verify = false;
        else if (auto v = val("--sizes=")) { o.sizes.clear(); for (auto& s : split(v)) o.sizes.push_back(std::stoll(s)); }
        else if (auto v = val("--algos=")) o.algos = split(v);
        else if (auto v = val("--threads=")) { o.threads.clear(); for (auto& s : split(v)) o.threads.push_back(std::stoi(s)); }
        else if (auto v = val("--deltas=")) { o.deltas.clear(); for (auto& s : split(v)) o.deltas.push_back(std::stoull(s)); }
        else if (auto v = val("--wmax=")) o.w_max = std::stoll(v);
        else if (auto v = val("--k=")) o.k = std::stoi(v);
        else if (auto v = val("--obstacle=")) o.obstacle_d = std::stof(v);
        else if (auto v = val("--seed=")) o.seed = std::stoull(v);
        else if (auto v = val("--reps=")) o.reps = std::stoi(v);
        else if (auto v = val("--warmup=")) o.warmup = std::stoi(v);
        else if (auto v = val("--min-reps=")) o.min_reps = std::stoi(v);
        else if (auto v = val("--targets=")) o.targets = std::stoi(v);
        else if (auto v = val("--budget=")) o.budget_s = std::stod(v);
        else if (auto v = val("--stop-ms=")) o.stop_ms = std::stod(v);
        else if (auto v = val("--csv=")) o.csv = v;
        else if (auto v = val("--raw=")) o.raw = v;
        else { std::cerr << "unknown option: " << a << "\n"; usage(); return false; }
    }
    return !o.sizes.empty();
}

// ---------------------------------------------------------------- algorithms

struct Algo {
    std::string label;
    bool parallel = false;
    ALGORITHM serial = ALGORITHM::DIJKSTRA;
    ParallelConfig par;
};

std::vector<Algo> build_algos(const Options& o) {
    std::vector<Algo> out;
    for (const auto& name : o.algos) {
        if (name == "dijkstra") {
            out.push_back({"Serial Dijkstra", false, ALGORITHM::DIJKSTRA, {}});
        } else if (name == "dial") {
            out.push_back({"Serial Dial", false, ALGORITHM::DIAL, {}});
        } else if (name == "omp") {
            for (int t : o.threads)
                for (std::uint64_t d : o.deltas) {
                    Algo a;
                    a.parallel = true;
                    a.par.backend = PARALLEL_BACKEND::OPENMP;
                    a.par.num_threads = t;
                    a.par.delta = d;
                    a.label = "OpenMP t=" + (t > 0 ? std::to_string(t) : std::string("max")) +
                              " d=" + (d > 0 ? std::to_string(d) : std::string("auto"));
                    out.push_back(a);
                }
        } else {
            std::cerr << "unknown algo '" << name << "' (use dijkstra, dial, omp)\n";
        }
    }
    return out;
}

struct RunOut {
    double wall_ms = 0.0;      // wall clock around the solver call, same for every algorithm
    double internal_ms = 0.0;  // solver's own timer (parallel only; excludes its allocations)
    int workers = 1;
    std::uint64_t delta = 0;
    FloodField ff;
};

// Same calls the driver and game make. Sets the target, times the call.
RunOut run_algo(Graph& g, const Algo& a, std::int64_t target) {
    g.p.t = target;
    RunOut o;
    const auto t0 = clk::now();
    if (a.parallel) {
        ParallelResult r = compute_flood_field_parallel(g, a.par);
        o.wall_ms = ms_since(t0);
        o.internal_ms = r.metrics.elapsed_ns / 1e6;
        o.workers = r.metrics.workers;
        o.delta = r.metrics.delta_used;
        o.ff = std::move(r.ff);
    } else {
        FloodField ff = compute_flood_field_serial(g, a.serial);
        o.wall_ms = ms_since(t0);
        o.ff = std::move(ff);
    }
    return o;
}

// ---------------------------------------------------------------- statistics

struct Stats {
    double avg = 0, med = 0, p95 = 0, min = 0, max = 0, sd = 0;
};

Stats summarize(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    double sum = 0;
    for (double x : v) sum += x;
    s.avg = sum / static_cast<double>(v.size());
    s.min = v.front();
    s.max = v.back();
    const std::size_t m = v.size() / 2;
    s.med = (v.size() % 2) ? v[m] : 0.5 * (v[m - 1] + v[m]);
    const std::size_t rank = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(v.size())));
    s.p95 = v[std::min(v.size() - 1, rank == 0 ? 0 : rank - 1)];
    double ss = 0;
    for (double x : v) ss += (x - s.avg) * (x - s.avg);
    s.sd = v.size() > 1 ? std::sqrt(ss / static_cast<double>(v.size() - 1)) : 0.0;
    return s;
}

// ---------------------------------------------------------------- targets

struct TargetInfo {
    std::vector<std::int64_t> targets;
    double passable_pct = 0.0;
    double min_reach_pct = 0.0; // of passable cells
};

// Picks passable targets whose flood field reaches most of the map, so a target stuck in a
// tiny enclosed pocket (near-instant solve) doesn't distort the timings. The graph's own
// target is tried first. Same targets are used for every algorithm.
TargetInfo pick_targets(Graph& g, int want, std::uint64_t seed) {
    TargetInfo info;
    const std::int64_t size = g.p.size;
    const std::int64_t own = g.p.t;

    std::int64_t passable = 0;
    for (std::int64_t i = 0; i < size; ++i)
        if (g.weights[i] != 0) ++passable;
    info.passable_pct = 100.0 * static_cast<double>(passable) / static_cast<double>(size);
    info.min_reach_pct = 100.0;

    std::uint64_t s = (seed ^ 0xA24BAED3963EE407ULL) | 1ULL;
    auto rnd = [&] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; };

    std::int64_t best_t = own;
    double best_frac = -1.0;
    for (int attempt = 0; attempt < want * 20 && static_cast<int>(info.targets.size()) < want; ++attempt) {
        const std::int64_t t = attempt == 0 ? own : static_cast<std::int64_t>(rnd() % static_cast<std::uint64_t>(size));
        if (t < 0 || t >= size || g.weights[t] == 0) continue;
        if (std::find(info.targets.begin(), info.targets.end(), t) != info.targets.end()) continue;

        g.p.t = t;
        const FloodField ff = compute_flood_field_serial(g, ALGORITHM::DIAL);
        const double frac = passable ? static_cast<double>(ff.reachable_cells) / static_cast<double>(passable) : 0.0;
        if (frac >= 0.5) {
            info.targets.push_back(t);
            info.min_reach_pct = std::min(info.min_reach_pct, 100.0 * frac);
        } else if (frac > best_frac) {
            best_frac = frac;
            best_t = t;
        }
    }
    if (info.targets.empty()) {
        std::fprintf(stderr, "warning: no target reaches >=50%% of passable cells; using best found (%.1f%%)\n",
                     100.0 * std::max(0.0, best_frac));
        info.targets.push_back(best_t);
        info.min_reach_pct = 100.0 * std::max(0.0, best_frac);
    }
    g.p.t = own;
    return info;
}

// ---------------------------------------------------------------- verification

// Distances must match the reference at every cell (directions may legitimately differ on ties),
// and the driver's Bellman optimality check must pass.
bool check_field(const Graph& g, const FloodField& ff, const FloodField* ref, std::string& why) {
    if (ref) {
        if (ff.cells.size() != ref->cells.size()) { why = "size mismatch"; return false; }
        if (ff.reachable_cells != ref->reachable_cells) { why = "reachable_cells differs"; return false; }
        for (std::size_t i = 0; i < ff.cells.size(); ++i)
            if (FloodField::unpack_dist(ff.cells[i]) != FloodField::unpack_dist(ref->cells[i])) {
                why = "distance differs at cell " + std::to_string(i);
                return false;
            }
    }
    if (!verify_bellman_optimality(g, ff)) { why = "Bellman optimality violated"; return false; }
    return true;
}

} // namespace

// ---------------------------------------------------------------- main

int main(int argc, char** argv) {
    Options o;
    if (!parse(argc, argv, o)) return 1;

    const std::vector<Algo> algos = build_algos(o);
    if (algos.empty()) { std::cerr << "no algorithms selected\n"; return 1; }
    const std::size_t A = algos.size();

    if (o.csv.has_parent_path()) fs::create_directories(o.csv.parent_path());
    if (o.raw.has_parent_path()) fs::create_directories(o.raw.parent_path());
    FILE* csv = std::fopen(o.csv.string().c_str(), "w");
    FILE* raw = std::fopen(o.raw.string().c_str(), "w");
    if (csv) std::fprintf(csv, "n,cells,passable_pct,min_reach_pct,algo,workers,delta,reps,avg_ms,median_ms,p95_ms,"
                               "min_ms,max_ms,stddev_ms,internal_avg_ms,speedup_vs_best_serial,verified\n");
    if (raw) std::fprintf(raw, "n,algo,rep,target,wall_ms,internal_ms\n");

    // For the crossover report: did config ai beat the best serial median at the i-th size run?
    std::vector<std::int64_t> sizes_run;
    std::vector<std::vector<char>> beat(A);

    volatile std::uint64_t sink = 0; // keeps results observable

    for (const std::int64_t n : o.sizes) {
        Graph g(n, o.w_max, o.k, o.obstacle_d, o.seed);
        const std::int64_t cells = g.p.size;
        const TargetInfo ti = pick_targets(g, o.targets, o.seed);
        const auto& targets = ti.targets;

        // Warm-up: page faults, thread-team spin-up, caches. Untimed.
        for (const auto& a : algos)
            for (int w = 0; w < o.warmup; ++w) {
                RunOut r = run_algo(g, a, targets[0]);
                sink = sink + r.ff.cells[static_cast<std::size_t>(targets[0])];
            }

        // Fresh sample vectors for THIS size only; nothing carries over between sizes.
        std::vector<std::vector<double>> wall(A), internal(A);
        std::vector<int> workers(A, 1);
        std::vector<std::uint64_t> delta_used(A, 0);

        // Interleaved: every rep runs every algorithm on the same target, with the starting
        // algorithm rotating each rep, so drift (thermals, frequency, background load) and
        // run-order effects land on all algorithms equally.
        const auto size_t0 = clk::now();
        for (int rep = 0; rep < o.reps; ++rep) {
            const std::int64_t t = targets[static_cast<std::size_t>(rep) % targets.size()];
            for (std::size_t j = 0; j < A; ++j) {
                const std::size_t ai = (j + static_cast<std::size_t>(rep)) % A;
                RunOut r = run_algo(g, algos[ai], t);
                wall[ai].push_back(r.wall_ms);
                internal[ai].push_back(r.internal_ms);
                workers[ai] = r.workers;
                delta_used[ai] = r.delta;
                sink = sink + r.ff.cells[static_cast<std::size_t>(t)];
                if (raw)
                    std::fprintf(raw, "%lld,%s,%d,%lld,%.4f,%.4f\n", static_cast<long long>(n),
                                 algos[ai].label.c_str(), rep, static_cast<long long>(t), r.wall_ms, r.internal_ms);
            }
            if (rep + 1 >= o.min_reps && std::chrono::duration<double>(clk::now() - size_t0).count() > o.budget_s) break;
        }

        // Correctness, untimed, on the first target.
        std::vector<std::string> verdict(A, "skipped");
        if (o.verify) {
            RunOut ref = run_algo(g, algos[0], targets[0]);
            for (std::size_t ai = 0; ai < A; ++ai) {
                std::string why;
                bool ok;
                if (ai == 0) {
                    ok = check_field(g, ref.ff, nullptr, why);
                } else {
                    RunOut r = run_algo(g, algos[ai], targets[0]);
                    ok = check_field(g, r.ff, &ref.ff, why);
                }
                verdict[ai] = ok ? "ok" : "FAIL: " + why;
            }
        }

        // Per-size statistics.
        std::vector<Stats> st(A), in_st(A);
        for (std::size_t ai = 0; ai < A; ++ai) {
            st[ai] = summarize(wall[ai]);
            in_st[ai] = summarize(internal[ai]);
        }
        // Reference for speedup: the fastest serial median at this size (or algo 0 if none).
        double best_serial = -1.0;
        for (std::size_t ai = 0; ai < A; ++ai)
            if (!algos[ai].parallel && (best_serial < 0 || st[ai].med < best_serial)) best_serial = st[ai].med;
        if (best_serial < 0) best_serial = st[0].med;

        const std::size_t reps_done = wall[0].size();
        std::printf("=== n = %lld  (%lld cells, %.1f%% passable, %zu targets, min reach %.1f%%, %zu reps) ===\n",
                    static_cast<long long>(n), static_cast<long long>(cells), ti.passable_pct, targets.size(),
                    ti.min_reach_pct, reps_done);
        std::printf("%-26s %4s %6s %10s %10s %10s %10s %10s %9s  %s\n", "algo", "thr", "delta", "avg ms", "median",
                    "p95", "min", "max", "vs serial", "check");

        bool too_slow = false;
        sizes_run.push_back(n);
        for (std::size_t ai = 0; ai < A; ++ai) {
            const double speedup = st[ai].med > 0 ? best_serial / st[ai].med : 0.0;
            beat[ai].push_back(algos[ai].parallel && st[ai].med < best_serial);
            if (st[ai].med > o.stop_ms) too_slow = true;

            std::printf("%-26s %4d %6llu %10.3f %10.3f %10.3f %10.3f %10.3f %8.2fx  %s\n", algos[ai].label.c_str(),
                        workers[ai], static_cast<unsigned long long>(delta_used[ai]), st[ai].avg, st[ai].med,
                        st[ai].p95, st[ai].min, st[ai].max, speedup, verdict[ai].c_str());
            if (csv)
                std::fprintf(csv, "%lld,%lld,%.2f,%.2f,%s,%d,%llu,%zu,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f,%s\n",
                             static_cast<long long>(n), static_cast<long long>(cells), ti.passable_pct,
                             ti.min_reach_pct, algos[ai].label.c_str(), workers[ai],
                             static_cast<unsigned long long>(delta_used[ai]), wall[ai].size(), st[ai].avg, st[ai].med,
                             st[ai].p95, st[ai].min, st[ai].max, st[ai].sd, algos[ai].parallel ? in_st[ai].avg : 0.0,
                             speedup, verdict[ai].c_str());
        }
        std::printf("\n");
        if (csv) std::fflush(csv);
        if (raw) std::fflush(raw);

        if (too_slow) {
            std::printf("Stopping: a median exceeded %.0f ms at n=%lld.\n\n", o.stop_ms, static_cast<long long>(n));
            break;
        }
    }

    // Crossover: smallest size from which the config beats the best serial median at that size
    // and keeps beating it at every larger size that was run.
    std::printf("Crossover vs best serial (wins at this size and every larger size run):\n");
    for (std::size_t ai = 0; ai < A; ++ai) {
        if (!algos[ai].parallel) continue;
        std::ptrdiff_t first = static_cast<std::ptrdiff_t>(beat[ai].size());
        while (first > 0 && beat[ai][static_cast<std::size_t>(first - 1)]) --first;
        if (first == static_cast<std::ptrdiff_t>(beat[ai].size()))
            std::printf("  %-26s not reached\n", algos[ai].label.c_str());
        else
            std::printf("  %-26s n = %lld\n", algos[ai].label.c_str(),
                        static_cast<long long>(sizes_run[static_cast<std::size_t>(first)]));
    }

    if (csv) std::fclose(csv);
    if (raw) std::fclose(raw);
    std::printf("\nWrote %s and %s\n", o.csv.string().c_str(), o.raw.string().c_str());
    (void)sink;
    return 0;
}