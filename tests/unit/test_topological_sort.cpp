#include <gtest/gtest.h>

#include <unordered_map>

#include "edgeai/analysis/topological_sort.hpp"
#include "test_helpers.hpp"

using namespace edgeai;

TEST(TopologicalSort, LinearChain) {
    auto g = test::ConvBnReluPool();
    EXPECT_EQ(analysis::TopologicalSort(g), (std::vector<ir::NodeId>{0, 1, 2, 3}));
}

TEST(TopologicalSort, OutOfOrderInsertion) {
    // Nodes added in reverse dependency order: c(y->z), b(x->y)
    ir::Graph g;
    g.AddInput("x");
    g.AddNode(test::MakeNode("c", "Relu", {"y"}, {"z"}));
    g.AddNode(test::MakeNode("b", "Relu", {"x"}, {"y"}));
    g.AddOutput("z");
    EXPECT_EQ(analysis::TopologicalSort(g), (std::vector<ir::NodeId>{1, 0}));
}

TEST(TopologicalSort, Diamond) {
    ir::Graph g;
    g.AddInput("x");
    g.AddNode(test::MakeNode("a", "Relu", {"x"}, {"a"}));
    g.AddNode(test::MakeNode("b", "Sigmoid", {"a"}, {"b"}));
    g.AddNode(test::MakeNode("c", "Relu", {"a"}, {"c"}));
    g.AddNode(test::MakeNode("d", "Add", {"b", "c"}, {"d"}));
    g.AddOutput("d");
    auto order = analysis::TopologicalSort(g);
    std::unordered_map<ir::NodeId, std::size_t> pos;
    for (std::size_t i = 0; i < order.size(); ++i) pos[order[i]] = i;
    EXPECT_LT(pos[0], pos[1]);
    EXPECT_LT(pos[0], pos[2]);
    EXPECT_LT(pos[1], pos[3]);
    EXPECT_LT(pos[2], pos[3]);
}

TEST(TopologicalSort, ThrowsOnCycle) {
    ir::Graph g;
    g.AddNode(test::MakeNode("a", "Relu", {"b_out"}, {"a_out"}));
    g.AddNode(test::MakeNode("b", "Relu", {"a_out"}, {"b_out"}));
    EXPECT_THROW(analysis::TopologicalSort(g), std::runtime_error);
}
