#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <vector>

#include "edgeai/kernels/activation.hpp"
#include "edgeai/kernels/gemm.hpp"

using namespace edgeai;

namespace {
double MaxAbsError(const std::vector<float>& a, const std::vector<float>& b) {
    double e = 0;
    for (std::size_t i = 0; i < a.size(); ++i) e = std::max(e, double(std::fabs(a[i] - b[i])));
    return e;
}
}  // namespace

class GemmTest : public ::testing::TestWithParam<std::tuple<int, int, int>> {};

TEST_P(GemmTest, BlockedMatchesNaive) {
    auto [M, N, K] = GetParam();
    std::mt19937 rng(0);
    std::uniform_real_distribution<float> d(-1, 1);
    std::vector<float> A(M * K), B(K * N), ref(M * N), out(M * N);
    for (auto& v : A) v = d(rng);
    for (auto& v : B) v = d(rng);
    kernels::GemmNaive(A.data(), B.data(), ref.data(), M, N, K);
    kernels::GemmBlocked(A.data(), B.data(), out.data(), M, N, K, 16);
    EXPECT_LT(MaxAbsError(ref, out), 1e-4);
#if defined(EDGEAI_HAS_AVX2)
    kernels::GemmAvx2(A.data(), B.data(), out.data(), M, N, K);
    EXPECT_LT(MaxAbsError(ref, out), 1e-4);
#endif
}

INSTANTIATE_TEST_SUITE_P(Shapes, GemmTest,
                         ::testing::Values(std::make_tuple(1, 1, 1), std::make_tuple(7, 13, 5),
                                           std::make_tuple(64, 64, 64),
                                           std::make_tuple(65, 33, 129)));

TEST(Activation, SoftmaxSumsToOne) {
    std::vector<float> x = {1000.f, 1001.f, 1002.f}, y(3);
    kernels::Softmax(x.data(), y.data(), 3);
    EXPECT_NEAR(y[0] + y[1] + y[2], 1.0f, 1e-6);
    EXPECT_GT(y[2], y[1]);
}

TEST(Activation, Relu) {
    std::vector<float> x = {-2.f, 0.f, 3.f}, y(3);
    kernels::Relu(x.data(), y.data(), 3);
    EXPECT_EQ(y, (std::vector<float>{0.f, 0.f, 3.f}));
}
