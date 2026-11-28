#include <gtest/gtest.h>

#include <cmath>

#include "edgeai/quant/affine_quant.hpp"
#include "edgeai/quant/fixed_point.hpp"

using namespace edgeai::quant;

TEST(AffineQuant, ZeroIsExactlyRepresentable) {
    auto p = ComputeAsymmetricParams(-1.3f, 4.7f);
    EXPECT_FLOAT_EQ(Dequantize(Quantize(0.0f, p), p), 0.0f);
}

TEST(AffineQuant, RoundTripErrorBoundedByHalfScale) {
    auto p = ComputeAsymmetricParams(-2.0f, 6.0f);
    for (float x = -2.0f; x <= 6.0f; x += 0.01f) {
        EXPECT_LE(std::fabs(Dequantize(Quantize(x, p), p) - x), p.scale / 2 + 1e-6f);
    }
}

TEST(AffineQuant, Saturates) {
    auto p = ComputeSymmetricParams(1.0f);
    EXPECT_EQ(Quantize(100.0f, p), 127);
    EXPECT_EQ(Quantize(-100.0f, p), -127);
}

TEST(FixedPoint, QFormatRoundTrip) {
    EXPECT_EQ(ToFixed(1.5f, 8), 384);
    EXPECT_FLOAT_EQ(FromFixed(384, 8), 1.5f);
}

TEST(FixedPoint, Int8DotWithInt32Accumulator) {
    std::int8_t a[4] = {127, 127, -128, 1}, b[4] = {127, 127, -128, -1};
    EXPECT_EQ(DotInt8(a, b, 4), 127 * 127 * 2 + 128 * 128 - 1);
}

TEST(FixedPoint, RequantizeMatchesFloat) {
    const double real = 0.0123;
    std::int32_t m;
    int shift;
    QuantizeMultiplier(real, &m, &shift);
    for (std::int32_t acc : {0, 1000, -1000, 5000, -10000}) {
        const int expected = std::clamp(static_cast<int>(std::lround(acc * real)), -128, 127);
        EXPECT_NEAR(Requantize(acc, m, shift, 0), expected, 1) << "acc=" << acc;
    }
}
