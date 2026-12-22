#include <cpso/cpso.hpp>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

using Rows = std::vector<std::vector<double>>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

Rows read_csv(const std::string& path, std::size_t count, std::size_t width) {
    std::ifstream file(path);
    std::string line;
    std::getline(file, line);
    Rows rows;
    while (std::getline(file, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream input(line);
        std::vector<double> row;
        double value;
        while (input >> value) row.push_back(value);
        require(row.size() == width, "invalid reference row");
        rows.push_back(row);
    }
    require(rows.size() == count, "missing or incomplete reference file");
    return rows;
}

void close(double x, double expected) {
    require(std::abs(x - expected) <= 2e-12 + 2e-11 * std::abs(expected),
            "reference mismatch");
}

template<class Error, class Function>
void expect_error(Function f) {
    try { f(); } catch (const Error&) { return; }
    throw std::runtime_error("expected exception");
}

void reference_tests(const std::string& dir) {
    for (const auto& r : read_csv(dir + "/steps.csv", 12, 10)) {
        const cpso::detail::Transition step(r[4], r[5], 1., 1., r[6], r[7]);
        const auto [x, v] = step(r[0], r[1], r[2], r[3]);
        close(x, r[8]);
        close(v, r[9]);
    }
    const auto data = read_csv(dir + "/trajectory.csv", 35, 7);
    std::size_t index = 0;
    auto loss = [&](const cpso::Point& x) {
        const auto& row = data.at(index++);
        close(x[0], row[2]);
        close(x[1], row[3]);
        return (x[0]-1.25)*(x[0]-1.25) + (x[1]-4.5)*(x[1]-4.5);
    };
    cpso::Options opt;
    opt.particles = 5;
    opt.max_iters = 6;
    auto r = cpso::minimize(loss, {{-3,4}, {1,7}}, opt);
    require(index == 35 && r.nfev == 35 && r.nit == 6 && r.history.size() == 7, "budget");
    close(r.x[0], data.back()[4]);
    close(r.x[1], data.back()[5]);
    close(r.fun, data.back()[6]);
    for (std::size_t i = 0; i < r.history.size(); ++i) close(r.history[i], data[5*i][6]);
}

void contract_tests() {
    cpso::Options opts;
    opts.particles = 1;
    opts.seed = 0;
    opts.c_c = opts.c_s = 0;
    opts.mu_max = opts.mu_min = 1;
    const auto constant = [](const cpso::Point& x) {
        require(x[0] >= 0 && x[0] <= 1, "box violation");
        return 2.0;
    };
    opts.max_iters = 0;
    const auto initial = cpso::minimize(constant, {{0,1}}, opts);
    require(initial.nfev == 1 && initial.history.size() == 1, "initialization");
    opts.max_iters = 40;
    const auto tied = cpso::minimize(constant, {{0,1}}, opts);
    require(tied.x == initial.x && tied.nfev == 41, "ties");
    expect_error<std::invalid_argument>([&]{ cpso::minimize(constant, {{1,1}}); });
    expect_error<std::invalid_argument>([&]{ cpso::minimize(constant, {}); });
    opts.dt = 0;
    expect_error<std::invalid_argument>([&]{ cpso::minimize(constant, {{0,1}}, opts); });
    expect_error<std::domain_error>([]{
        cpso::minimize([](const cpso::Point&){return std::numeric_limits<double>::quiet_NaN();},
                       {{0,1}});
    });
    const auto pi = std::acos(-1.0);
    const auto rastrigin = [pi](const cpso::Point& x) {
        double f = 0;
        for (auto t : x) {
            double z = t - pi;
            f += z * z + 500 * (1 - std::cos(2 * (2.0 / 25) * pi * z));
        }
        return f;
    };
    cpso::Options paper;
    paper.max_iters = 50;
    auto r = cpso::minimize(rastrigin, {{-100,100},{-100,100}}, paper);
    for (auto t : r.x) require(std::abs(t-pi) < 1e-6, "Eq. 19");
    require(r.nfev == 5100 && std::is_sorted(r.history.rbegin(),r.history.rend()), "trace");
}

int main(int argc, char** argv) {
    try {
        require(argc == 2, "usage: cpso_tests tests/reference");
        reference_tests(argv[1]);
        contract_tests();
        std::cout << "CPSO reference and contract tests passed.\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
