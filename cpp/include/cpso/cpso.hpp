// SPDX-License-Identifier: Apache-2.0
#ifndef CPSO_CPSO_HPP
#define CPSO_CPSO_HPP

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace cpso {
using Point = std::vector<double>;
using Bounds = std::vector<std::pair<double, double>>;

struct Options {
    std::size_t particles = 100;
    std::size_t max_iters = 100;
    double dt = 3.6;
    double c_c = 2.05;
    double c_s = 2.05;
    double mu_max = 0.9;
    double mu_min = 0.4;
    std::uint32_t seed = 42;
};

struct Result {
    Point x;
    double fun;
    std::size_t nit;
    std::size_t nfev;
    std::vector<double> history;
    std::uint32_t seed;
};

namespace detail {
// Construct the same 53-bit fraction as the NumPy MT19937 RandomState.
inline double uniform(std::mt19937& engine) {
    const auto high = engine() >> 5;
    const auto low = engine() >> 6;
    return (static_cast<double>(high) * 67108864.0 + static_cast<double>(low))
           / 9007199254740992.0;
}

// One particle, one interval. The local time coordinate runs from 0 to dt.
struct Transition {
    using Complex = std::complex<double>;
    double c_c, c_s, r_1, r_2, dt, omega_k_sq;
    Complex lambda_1_k, lambda_2_k, exp_1, exp_2;

    Transition(double cognitive, double social, double random_1, double random_2,
               double mu_k, double duration)
        : c_c(cognitive), c_s(social), r_1(random_1), r_2(random_2), dt(duration),
          omega_k_sq(c_c * r_1 + c_s * r_2) {
        // Eqs. (6) and (13). The same roots apply to every coordinate.
        const double omega_k = std::sqrt(omega_k_sq);
        if (omega_k == 0) {
            // The characteristic equation of (5) remains defined.
            lambda_1_k = -(1 - mu_k);
            lambda_2_k = 0;
        } else {
            const double zeta_k = (1 - mu_k) / (2 * omega_k);
            const auto root = std::sqrt(Complex(zeta_k * zeta_k - 1));
            lambda_1_k = -omega_k * (zeta_k + root);
            lambda_2_k = -omega_k * (zeta_k - root);
        }
        exp_1 = std::exp(lambda_1_k * dt);
        exp_2 = std::exp(lambda_2_k * dt);
    }

    std::pair<double, double> operator()(double p_k, double p_dot_k,
                                         double p_ib, double p_gb) const {
        // Preserve the factors in the forcing of Eq. (5).
        const double f_k = c_c * r_1 * p_ib + c_s * r_2 * p_gb;
        const double particular = omega_k_sq == 0 ? 0 : f_k / omega_k_sq;
        if (lambda_1_k != lambda_2_k) {
            // Eq. (15) at the local origin, then Eq. (14) and its derivative.
            const auto c_1_k = ((p_k-particular)*lambda_2_k - p_dot_k)
                               / (lambda_2_k-lambda_1_k);
            const auto c_2_k = (p_dot_k - (p_k-particular)*lambda_1_k)
                               / (lambda_2_k-lambda_1_k);
            auto p_next = c_1_k * exp_1 + c_2_k * exp_2 + particular;
            auto p_dot_next = lambda_1_k * c_1_k * exp_1 + lambda_2_k * c_2_k * exp_2;

            // Regroup the same two terms when close real roots cause cancellation.
            if (lambda_1_k.imag() == 0 && std::abs(lambda_2_k-lambda_1_k)*dt < 1e-4) {
                const double gap = (lambda_1_k-lambda_2_k).real();
                const auto correction = c_1_k * std::expm1(gap * dt);
                p_next = particular + exp_2 * (p_k - particular + correction);
                p_dot_next = exp_2 * (p_dot_k + lambda_1_k * correction);
            }
            return {p_next.real(), p_dot_next.real()};
        } else {
            // Eqs. (17)-(18) at the local origin, then (16) and its derivative.
            const double lambda_bar_k = lambda_1_k.real();
            const double c_1_k = p_k - particular;
            const double c_2_k = p_dot_k - lambda_bar_k * (p_k-particular);
            const double exp_k = exp_1.real();
            const double p_next = (c_1_k + c_2_k * dt) * exp_k + particular;
            const double p_dot_next = (c_2_k + lambda_bar_k * (c_1_k + c_2_k * dt)) * exp_k;
            return {p_next, p_dot_next};
        }
    }
};

inline void validate(const Bounds& bounds, const Options& o) {
    if (bounds.empty() || o.particles == 0)
        throw std::invalid_argument("CPSO needs dimensions and particles");
    for (const auto& [lo, hi] : bounds)
        if (!(hi > lo) || !std::isfinite(hi - lo))
            throw std::invalid_argument("bounds must have finite positive width");
    if (!(o.dt > 0 && std::isfinite(o.dt) && o.c_c >= 0 && o.c_s >= 0 &&
          std::isfinite(o.c_c + o.c_s) && o.mu_min >= 0 &&
          o.mu_max >= o.mu_min && o.mu_max <= 1))
        throw std::invalid_argument("invalid CPSO parameters");
    if (o.max_iters >= std::numeric_limits<std::size_t>::max() / o.particles)
        throw std::overflow_error("CPSO evaluation count overflows size_t");
}
}  // namespace detail

/// Minimize a scalar objective accepting const Point&. Exceptions propagate.
template<class Objective>
Result minimize(Objective&& objective, const Bounds& bounds, const Options& opt = {}) {
    detail::validate(bounds, opt);
    const auto N_p = opt.particles;
    const auto N = opt.max_iters;
    const auto n = bounds.size();
    std::mt19937 rng(opt.seed == 0 ? 5489u : opt.seed);
    std::vector<Point> p_k(N_p, Point(n)), p_dot_k(N_p, Point(n));
    for (auto& row : p_k)
        for (std::size_t j = 0; j < n; ++j) {
            const auto [lo, hi] = bounds[j];
            row[j] = lo + (hi - lo) * detail::uniform(rng);
        }
    for (auto& row : p_dot_k)
        for (std::size_t j = 0; j < n; ++j)
            row[j] = (0.2 * detail::uniform(rng) - 0.1) *
                     (bounds[j].second - bounds[j].first);

    auto p_ib = p_k;
    constexpr double infinity = std::numeric_limits<double>::infinity();
    std::vector<double> costs(N_p, infinity), r_1(N_p);
    Result out{{}, infinity, N, 0, {}, opt.seed};
    auto& p_gb = out.x;
    out.history.reserve(N + 1);
    auto evaluate = [&] {
        for (std::size_t i = 0; i < N_p; ++i) {
            const double current = std::invoke(objective, std::as_const(p_k[i]));
            ++out.nfev;
            if (!std::isfinite(current))
                throw std::domain_error("objective returned a nonfinite value");
            if (current < costs[i]) {
                p_ib[i] = p_k[i];
                costs[i] = current;
            }
            if (current < out.fun) {
                p_gb = p_k[i];
                out.fun = current;
            }
        }
        out.history.push_back(out.fun);
    };
    evaluate();
    for (std::size_t k = 0; k < N; ++k) {
        const double fraction = N == 1 ? 0.0 :
            static_cast<double>(k) / static_cast<double>(N - 1);
        const double mu_k = opt.mu_max - (opt.mu_max - opt.mu_min) * fraction;
        for (auto& value : r_1) value = detail::uniform(rng);
        for (std::size_t i = 0; i < N_p; ++i) {
            const double r_2 = detail::uniform(rng);
            const detail::Transition step(opt.c_c, opt.c_s, r_1[i], r_2, mu_k, opt.dt);
            for (std::size_t j = 0; j < n; ++j) {
                const auto [pos, vel] = step(p_k[i][j], p_dot_k[i][j], p_ib[i][j], p_gb[j]);
                if (!std::isfinite(pos) || !std::isfinite(vel))
                    throw std::overflow_error("nonfinite CPSO state");
                p_k[i][j] = std::clamp(pos, bounds[j].first, bounds[j].second);
                p_dot_k[i][j] = vel;
            }
        }
        evaluate();
    }
    return out;
}
}  // namespace cpso
#endif
