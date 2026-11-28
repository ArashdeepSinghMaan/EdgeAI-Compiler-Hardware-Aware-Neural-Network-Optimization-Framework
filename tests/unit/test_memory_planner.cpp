#include <gtest/gtest.h>

#include "edgeai/memory/memory_planner.hpp"
#include "test_helpers.hpp"

using namespace edgeai;

TEST(MemoryPlanner, ReusesBuffersInLinearChain) {
    // x -> r1 -> t1 -> r2 -> t2 -> r3 -> t3 -> r4 -> y
    ir::Graph g;
    g.AddTensor(test::Fp32("x", {1024}));
    g.AddInput("x");
    std::string prev = "x";
    for (int i = 1; i <= 3; ++i) {
        auto t = "t" + std::to_string(i);
        g.AddTensor(test::Fp32(t, {1024}));
        g.AddNode(test::MakeNode("r" + std::to_string(i), "Relu", {prev}, {t}));
        prev = t;
    }
    g.AddTensor(test::Fp32("y", {1024}));
    g.AddNode(test::MakeNode("r4", "Relu", {prev}, {"y"}));
    g.AddOutput("y");

    auto plan = memory::PlanMemory(g);
    EXPECT_EQ(plan.lifetimes.size(), 3u);
    EXPECT_EQ(plan.naive_size, 3 * 4096);
    // At most two intermediates are alive at once (producer + consumer).
    EXPECT_EQ(plan.arena_size, 2 * 4096);
    EXPECT_NE(plan.offsets.at("t1"), plan.offsets.at("t2"));
    EXPECT_EQ(plan.offsets.at("t1"), plan.offsets.at("t3"));
}

TEST(MemoryPlanner, ExcludesInputsOutputsConstants) {
    auto g = test::ConvBnReluPool();
    auto plan = memory::PlanMemory(g);
    EXPECT_EQ(plan.offsets.count("input"), 0u);
    EXPECT_EQ(plan.offsets.count("pool_0"), 0u);
    EXPECT_EQ(plan.offsets.count("w"), 0u);
    EXPECT_EQ(plan.offsets.size(), 3u);
}
