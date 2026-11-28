#include <gtest/gtest.h>

#include <sstream>

#include "test_helpers.hpp"

using namespace edgeai;

TEST(Graph, BuildsAndValidates) {
    auto g = test::ConvBnReluPool();
    EXPECT_EQ(g.NumLiveNodes(), 4u);
    std::string err;
    EXPECT_TRUE(g.Validate(&err)) << err;
    EXPECT_EQ(g.Producer("relu_0"), 2);
    EXPECT_EQ(g.Consumers("conv_0"), std::vector<ir::NodeId>{1});
    EXPECT_EQ(g.Producer("input"), ir::kInvalidNode);
}

TEST(Graph, DetectsUndefinedInput) {
    ir::Graph g;
    g.AddNode(test::MakeNode("r", "Relu", {"missing"}, {"y"}));
    g.AddOutput("y");
    std::string err;
    EXPECT_FALSE(g.Validate(&err));
    EXPECT_NE(err.find("missing"), std::string::npos);
}

TEST(Graph, DetectsMultipleProducers) {
    ir::Graph g;
    g.AddInput("x");
    g.AddNode(test::MakeNode("a", "Relu", {"x"}, {"y"}));
    g.AddNode(test::MakeNode("b", "Relu", {"x"}, {"y"}));
    EXPECT_FALSE(g.Validate());
}

TEST(TensorInfo, SizeComputation) {
    auto t = test::Fp32("t", {1, 32, 112, 112});
    EXPECT_EQ(t.NumElements(), 32 * 112 * 112);
    EXPECT_EQ(t.SizeInBytes(), 32 * 112 * 112 * 4);
    t.shape[0] = -1;
    EXPECT_FALSE(t.HasStaticShape());
    EXPECT_EQ(t.NumElements(), -1);
}

TEST(Graph, PrintsIr) {
    auto g = test::ConvBnReluPool();
    std::ostringstream os;
    g.Print(os);
    EXPECT_NE(os.str().find("Node 0: Conv"), std::string::npos);
    EXPECT_NE(os.str().find("[1, 32, 112, 112]"), std::string::npos);
}
