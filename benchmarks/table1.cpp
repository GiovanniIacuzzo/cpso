// First CPSO setting in Table 1. Redirect stdout to a fresh CSV file.
#include <cpso/cpso.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    const double pi = std::acos(-1.0);
    const auto objective = [pi](const cpso::Point& x) {
        double f = 0;
        for (auto t : x) {
            const double z = t - pi;
            f += z * z + 500 * (1 - std::cos(2 * (2.0 / 25) * pi * z));
        }
        return f;
    };
    cpso::Options opt;
    opt.particles = 100;
    opt.max_iters = 50;
    opt.dt = 3.6;
    std::cout << "seed,x1,x2,fun,max_error,success,nfev\n" << std::setprecision(17);
    for (opt.seed = 1; opt.seed <= 1000; ++opt.seed) {
        const auto r = cpso::minimize(objective, {{-100,100},{-100,100}}, opt);
        const auto error = std::max(std::abs(r.x[0]-pi), std::abs(r.x[1]-pi));
        std::cout << r.seed << ',' << r.x[0] << ',' << r.x[1] << ',' << r.fun << ','
                  << error << ',' << (error < 1e-6) << ',' << r.nfev << '\n';
    }
}
