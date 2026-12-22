#include <cpso/cpso.hpp>
#include <cmath>
#include <iomanip>
#include <iostream>

int main() {
    const double pi = std::acos(-1.0);
    const auto sphere = [pi](const cpso::Point& x) {
        double f = 0;
        for (double t : x) f += (t - pi) * (t - pi);
        return f;
    };
    cpso::Options options;
    options.seed = 42;
    const auto r = cpso::minimize(sphere, {{-10, 10}, {-10, 10}}, options);
    std::cout << std::setprecision(12) << "x = [" << r.x[0] << ", " << r.x[1]
              << "], f = " << r.fun << ", evaluations = " << r.nfev << '\n';
    return r.fun < 1e-10 && r.nfev == 10100 ? 0 : 1;
}
