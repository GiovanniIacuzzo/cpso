#include <cpso/cpso.hpp>
#include <cmath>
#include <iostream>

int main() {
    const double pi = std::acos(-1.0);
    const auto objective = [pi](const cpso::Point& x) {
        double f = 0;
        for (double t : x) {
            const double z = t - pi;
            f += z * z + 500 * (1 - std::cos(2 * (2.0 / 25) * pi * z));
        }
        return f;
    };
    cpso::Options options;
    options.max_iters = 50;
    const auto r = cpso::minimize(objective, {{-100, 100}, {-100, 100}}, options);
    const double error = std::max(std::abs(r.x[0] - pi), std::abs(r.x[1] - pi));
    std::cout << "Maximum coordinate error " << error << ", success "
              << (error < 1e-6) << '\n';
}
